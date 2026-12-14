"""Exact-budget RGB defects. NumPy only; run: python defects.py --selftest.

Seed provenance: thesis section 2.4.1, final-confirmation mask() in
an earlier internal runner (same RNG and constants)
SHA-256: 24c5a46c24a38dfa2a7719fbff5382b9453a7ac49825976c689ad9b57abdeadc
The filename SHA-256/first-eight-hex/SeedSequence pattern is reused;
entropy ordering and constants are fixed.
"""
import argparse
import hashlib
import numpy as np

TRAIN_MORPHOLOGIES = ('dots', 'col1', 'col7', 'clu3', 'clu9')
MORPHOLOGIES = TRAIN_MORPHOLOGIES + ('row3', 'mixed')
CONDITIONS = ('clean', 'dots_0.1', 'dots_1', 'col1_0.1', 'col1_1',
              'col7_0.1', 'col7_1', 'clu3_0.1', 'clu3_1', 'clu9_0.1',
              'clu9_1', 'row3_1', 'mixed_1', 'dots_1_maskerr', 'clu3_1_maskerr')
SEEDS = (401, 502, 603)


def test_seed(filename, condition, seed_id, mask_error=False):
    """Use the complete filename (including extension), never its absolute path."""
    if condition not in CONDITIONS or seed_id not in SEEDS:
        raise ValueError((condition, seed_id))
    base = condition.removesuffix('_maskerr')
    entropy = [int(hashlib.sha256(filename.encode('utf-8')).hexdigest()[:8], 16),
               CONDITIONS.index(base), seed_id, 20261117]
    if mask_error:
        entropy.append(777)
    return np.random.SeedSequence(entropy)


def condition_spec(condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    if condition == 'clean':
        return 'dots', 0.0
    morph, percent = condition.removesuffix('_maskerr').rsplit('_', 1)
    return morph, float(percent) / 100


def generate_mask(h, w, morphology, coverage, seed):
    """Return uint8 0/1 mask, uint8 values, int32 unit IDs (zero off mask).

    Amendment 1: units may overlap and K counts UNIQUE defective pixels.
    Sample full-unit origins inside the image. Crop the final unit's raster
    prefix through its last needed previously valid pixel. Overlapping pixels
    get the later unit ID and its single 50/50 dead/hot value. Mixed shares
    count newly covered pixels, with remainders assigned in morphology order.
    """
    if not isinstance(h, (int, np.integer)) or not isinstance(w, (int, np.integer)) or min(h, w) <= 0:
        raise ValueError('h and w must be positive integers')
    if morphology not in MORPHOLOGIES or not np.isfinite(coverage) or not 0 <= coverage <= 1:
        raise ValueError((morphology, coverage))
    k = round(float(coverage) * h * w)
    mask = np.zeros((h, w), np.uint8)
    values = np.zeros((h, w), np.uint8)
    units = np.zeros((h, w), np.int32)
    rng = np.random.default_rng(seed)
    if morphology == 'mixed':
        q, r = divmod(k, 6)
        shares = [(m, q + int(i < r)) for i, m in enumerate(MORPHOLOGIES[:6])]
    else:
        shares = [(morphology, k)]
    uid = 0
    for morph, budget in shares:
        bh, bw = {'dots': (1, 1), 'col1': (h, 1), 'col7': (h, 7),
                  'clu3': (3, 3), 'clu9': (9, 9), 'row3': (3, w)}[morph]
        if budget and (bh > h or bw > w):
            raise ValueError(f'{morph} unit cannot fit {h}x{w}')
        raster = np.arange(bh * bw) if budget else np.empty(0, dtype=int)
        dy, dx = raster // bw, raster % bw
        while budget:
            y, x = int(rng.integers(h - bh + 1)), int(rng.integers(w - bw + 1))
            yy, xx = y + dy, x + dx
            fresh = np.flatnonzero(mask[yy, xx] == 0)
            added = min(budget, len(fresh))
            if len(fresh) >= budget:
                # Crop the UNIT, including earlier overlaps in that prefix.
                end = int(fresh[budget - 1]) + 1
                yy, xx = yy[:end], xx[:end]
            uid += 1
            mask[yy, xx] = 1
            units[yy, xx] = uid
            values[yy, xx] = np.uint8(255 * int(rng.integers(2)))
            budget -= added
    assert int(mask.sum()) == k
    return mask, values, units


def apply_defects(image, mask, values):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected HxWx3 uint8 RGB/BGR image')
    if image.shape[:2] != mask.shape or mask.shape != values.shape:
        raise ValueError('Image/mask/value shapes differ')
    out = image.copy()
    out[mask != 0] = values[mask != 0, None]
    return out


def drop_units(mask, unit_ids, fraction, seed):
    """Drop round(fraction*n) generated IDs and only their owned pixels.

    n is the largest ID (generated unit count). Overwritten IDs can have no
    pixels left; dropping one still counts as dropping a generated unit.
    """
    if mask.shape != unit_ids.shape or not 0 <= fraction <= 1:
        raise ValueError('Invalid mask, unit IDs or fraction')
    if not np.array_equal(mask != 0, unit_ids != 0):
        raise ValueError('Unit IDs must describe the complete true mask')
    ids = np.arange(1, int(unit_ids.max()) + 1, dtype=np.int32)
    selected = np.random.default_rng(seed).choice(ids, round(fraction * len(ids)), replace=False)
    out = mask.copy()
    out[np.isin(unit_ids, selected)] = 0
    return out


def selftest():
    # Synthetic only: no training, OpenCV or dataset access.
    cases = 0
    for h, w in [(97, 113), (640, 640), (765, 1360)]:
        for morph in MORPHOLOGIES:
            for c in (0.0, 0.0005, 0.001, 0.01, 0.02):
                a = generate_mask(h, w, morph, c, np.random.SeedSequence([42, 7]))
                b = generate_mask(h, w, morph, c, np.random.SeedSequence([42, 7]))
                assert all(np.array_equal(x, y) for x, y in zip(a, b))
                m, v, u = a
                assert m.dtype == v.dtype == np.uint8 and u.dtype == np.int32
                assert m.shape == v.shape == u.shape == (h, w)
                assert m.sum() == round(c * h * w) and np.array_equal(m != 0, u != 0)
                assert set(np.unique(v)).issubset({0, 255}) and np.all(v[m == 0] == 0)
                ids = np.unique(u[u > 0])
                assert np.all(ids > 0) and (not len(ids) or ids[-1] == u.max())
                for uid in ids[np.linspace(0,len(ids)-1,min(12,len(ids)),dtype=int)] if len(ids) else []:
                    yy, xx = np.nonzero(u == uid)
                    assert 0 <= yy.min() <= yy.max() < h and 0 <= xx.min() <= xx.max() < w
                    assert len(np.unique(v[u == uid])) == 1
                    if morph != 'mixed':
                        bh, bw = {'dots': (1,1), 'col1': (h,1), 'col7': (h,7),
                                  'clu3': (3,3), 'clu9': (9,9), 'row3': (3,w)}[morph]
                        assert np.ptp(yy)+1 <= bh and np.ptp(xx)+1 <= bw
                dropped = np.random.default_rng(17).choice(
                    np.arange(1, int(u.max())+1, dtype=np.int32), round(.1*int(u.max())), replace=False)
                want = m.copy()
                want[np.isin(u, dropped)] = 0
                supplied = drop_units(m, u, .1, 17)
                assert np.array_equal(supplied, want)
                assert np.array_equal(supplied, drop_units(m, u, .1, 17))
                assert np.array_equal(drop_units(m, u, 0, 2), m)
                assert not drop_units(m, u, 1, 2).any()
                image = np.full((h, w, 3), 77, np.uint8)
                out = apply_defects(image, m, v)
                assert np.all(out[m == 0] == 77) and np.all(out[m != 0] == v[m != 0, None])
                assert np.all(image == 77)
                cases += 1

    # Independent scalar placement reference: checks raster cropping, mixed
    # incremental shares, overlap ownership and per-unit value sampling.
    def reference(h, w, morph, c, seed):
        k = round(c*h*w)
        q, r = divmod(k, 6)
        shares = [(m, q+int(i<r)) for i,m in enumerate(MORPHOLOGIES[:6])] if morph == 'mixed' else [(morph,k)]
        rng = np.random.default_rng(seed)
        mask = np.zeros((h,w),np.uint8)
        values = np.zeros_like(mask)
        units = np.zeros((h,w),np.int32)
        uid = overlaps = 0
        increments = []
        for m,budget in shares:
            bh,bw = {'dots':(1,1),'col1':(h,1),'col7':(h,7),
                     'clu3':(3,3),'clu9':(9,9),'row3':(3,w)}[m]
            before = int(mask.sum())
            while budget:
                y,x = int(rng.integers(h-bh+1)),int(rng.integers(w-bw+1))
                pixels = []
                new = 0
                for dy in range(bh):
                    for dx in range(bw):
                        yy,xx = y+dy,x+dx
                        pixels.append((yy,xx))
                        new += int(mask[yy,xx] == 0)
                        if new == budget:
                            break
                    if new == budget:
                        break
                uid += 1
                value = 255*int(rng.integers(2))
                for yy,xx in pixels:
                    overlaps += int(mask[yy,xx] != 0)
                    mask[yy,xx],values[yy,xx],units[yy,xx] = 1,value,uid
                budget -= new
            increments.append(int(mask.sum())-before)
        return (mask,values,units),increments,overlaps

    for fixture in [(640,640,'mixed',.01,5),(9,10,'clu9',1.,11),
                    (17,19,'col7',.6,8),(17,19,'row3',.6,8),
                    (17,19,'clu3',.6,8),(17,19,'dots',.6,8)]:
        want,shares,overlaps = reference(*fixture)
        got = generate_mask(*fixture)
        assert all(np.array_equal(a,b) for a,b in zip(got,want))
        assert overlaps > 0
        if fixture[2] == 'mixed':
            k = round(fixture[3]*fixture[0]*fixture[1])
            q,r = divmod(k,6)
            assert shares == [q+int(i<r) for i in range(6)]
    for base,err in [('dots_1','dots_1_maskerr'),('clu3_1','clu3_1_maskerr')]:
        a = generate_mask(97,113,*condition_spec(base),test_seed('a.jpg',base,401))
        b = generate_mask(97,113,*condition_spec(err),test_seed('a.jpg',err,401))
        assert all(np.array_equal(x,y) for x,y in zip(a,b))
        assert test_seed('a.jpg',err,401,True).entropy[-1] == 777
    m,v,_ = generate_mask(640,640,'dots',.02,7)
    assert .45 < np.mean(v[m != 0] == 255) < .55
    # At 640x640, col1's final unit has 256 pixels, in raster order.
    _,_,u = generate_mask(640,640,'col1',.01,5)
    yy,xx = np.nonzero(u == u.max())
    assert np.array_equal(yy,np.arange(256)) and len(np.unique(xx)) == 1
    print(f'PASS: {cases} exact-budget/reproducibility cases; overlap/raster/mixed reference; ownership drops; seed aliases; hot/dead balance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        parser.print_help()
