"""D3 learned RAW front-end on top of an Ultralytics YOLOv8 DetectionModel.

The data loader gives 8-bit sRGB batches (RGB, [0, 1]). Inside the model:
  sRGB -> linear -> RGGB Bayer mosaic (R at (0, 0)) -> [training only: Bayer defects, dead = 0, hot = 1]
  -> fixed bilinear demosaic -> sRGB curve = base image
  + learned residual from the packed RGGB planes (4 ch, half resolution; +1 listed-map channel for A6)
The residual's last conv is zero-initialised, so at step 0 the front-end equals the fixed (standard) ISP.
Front-end runs in float32 with autocast off.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel

from defects import TRAIN_MORPHOLOGIES, generate_mask


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(1e-8) ** 2.4)


def linear_to_srgb(y):
    y = y.clamp(0, 1)
    return torch.where(y <= 0.0031308, 12.92 * y, 1.055 * y.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def cfa_masks(h, w, device):
    yy = torch.arange(h, device=device)[:, None] % 2
    xx = torch.arange(w, device=device)[None, :] % 2
    r = ((yy == 0) & (xx == 0)).float()
    b = ((yy == 1) & (xx == 1)).float()
    g = 1 - r - b
    return torch.stack([r, g, b])[None]  # 1,3,H,W


def mosaic(lin):
    m = cfa_masks(lin.shape[-2], lin.shape[-1], lin.device)
    return (lin * m).sum(1, keepdim=True)  # B,1,H,W


def bayer_from_rgb(x):
    return mosaic(srgb_to_linear(x))


_K_G = torch.tensor([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=torch.float32) / 4
_K_RB = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 4


def demosaic_bilinear(bayer):
    """Bilinear demosaic; reflect padding of 1 keeps the CFA parity at the borders."""
    m = cfa_masks(bayer.shape[-2], bayer.shape[-1], bayer.device)
    planes = F.pad(bayer * m, (1, 1, 1, 1), mode='reflect')
    k = torch.stack([_K_RB, _K_G, _K_RB])[:, None].to(bayer.device)
    return F.conv2d(planes, k, groups=3)


def pack(bayer):
    return torch.cat([bayer[..., 0::2, 0::2], bayer[..., 0::2, 1::2],
                      bayer[..., 1::2, 0::2], bayer[..., 1::2, 1::2]], 1)


class RawFront(nn.Module):
    def __init__(self, in_mask=False, width=32, depth=4, train_defects=True, p_defect=0.5, map_drop=0.0, seed=0,
                 learn=True):
        """learn=False: residual switched off (fixed standard ISP). map_drop: float, or (lo, hi) for a per-image
        drop rate drawn uniform in [lo, hi] (share of true defects left out of the listed map)."""
        super().__init__()
        self.in_mask, self.train_defects, self.p_defect, self.map_drop = in_mask, train_defects, p_defect, map_drop
        self.learn = learn
        cin = 4 + int(in_mask)
        layers = [nn.Conv2d(cin, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 1):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(width, 12, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.rng = np.random.default_rng(seed)
        self.eval_defects = None  # optional (bayer_mask, values, listed_mask) for evaluation
        self.eval_bayer = None   # optional B,1,H,W linear Bayer override for evaluation
        self.bypass = False      # input is already repaired sRGB during evaluation

    def _train_defects(self, b, h, w, device):
        mask = np.zeros((b, h, w), np.uint8)
        vals = np.zeros((b, h, w), np.uint8)
        for i in range(b):
            if self.rng.random() < self.p_defect:
                morph = TRAIN_MORPHOLOGIES[int(self.rng.integers(5))]
                cov = float(np.exp(self.rng.uniform(np.log(.0005), np.log(.02))))
                m, v, _ = generate_mask(h, w, morph, cov, self.rng)
                mask[i], vals[i] = m, v
        mask = torch.from_numpy(mask).to(device)[:, None].float()
        vals = (torch.from_numpy(vals).to(device)[:, None] >= 128).float()
        listed = mask
        if isinstance(self.map_drop, (tuple, list)):
            lo, hi = self.map_drop
            rate = torch.from_numpy(self.rng.uniform(lo, hi, b)).float().to(device)[:, None, None, None]
            listed = mask * (torch.rand_like(mask) >= rate).float()
        elif self.map_drop > 0:
            listed = mask * (torch.rand_like(mask) >= self.map_drop).float()
        return mask, vals, listed

    def forward(self, x):
        # Older serialized checkpoints predate the two evaluation controls.
        if not self.training and getattr(self, 'bypass', False):
            return x
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            b, _, h, w = x.shape
            override = None if self.training else getattr(self, 'eval_bayer', None)
            listed = None
            if override is not None:
                bayer = override.float()
            else:
                bayer = bayer_from_rgb(x)
                if self.training and self.train_defects:
                    mask, vals, listed = self._train_defects(b, h, w, x.device)
                    bayer = bayer * (1 - mask) + vals * mask
                elif self.eval_defects is not None:
                    mask, vals, listed = self.eval_defects
                    bayer = bayer * (1 - mask) + vals * mask
            base = linear_to_srgb(demosaic_bilinear(bayer))
            if not self.learn:
                return base.clamp(0, 1).to(dtype)
            inp = pack(bayer)
            if self.in_mask:
                lm = listed if listed is not None else torch.zeros_like(bayer)
                inp = torch.cat([inp, F.max_pool2d(lm, 2)], 1)
            wdt = self.head.weight.dtype  # half when Ultralytics validates a saved fp16 checkpoint
            res = F.pixel_shuffle(self.head(self.body(inp.to(wdt))), 2).float()
            out = (base + res).clamp(0, 1)
        return out.to(dtype)


class RawDetectionModel(DetectionModel):
    def __init__(self, cfg='yolov8s.yaml', ch=3, nc=None, verbose=True, front_kwargs=None):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.raw_front = RawFront(**(front_kwargs or {}))

    def _predict_once(self, x, profile=False, embed=None):
        front = getattr(self, 'raw_front', None)
        if front is not None:
            x = front(x)
        return super()._predict_once(x, profile, embed)
