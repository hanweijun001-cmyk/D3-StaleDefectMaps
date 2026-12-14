"""Verbatim thesis repair functions; no historical project imports."""
import numpy as np
import cv2

# Source: earlier evaluation code of this project (unchanged logic).
# SHA-256 (complete source file): 6e80225b5b96f1579d48e60364ccdbd392c25cee6961105c175517f29b6607c8
def simple(a,m,method):
    out=a.copy();ys,xs=np.nonzero(m);remaining=np.arange(len(ys));fallback=[0,0,0,0]
    if not len(ys):return out,fallback
    h,w=m.shape
    # Simultaneous replacement: only originally valid neighbors contribute.
    for stage,radius in enumerate([1,2,3]):
        if not len(remaining):break
        yy=ys[remaining];xx=xs[remaining]
        offsets=np.array([(dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1) if dy or dx])
        gy=yy[:,None]+offsets[:,0];gx=xx[:,None]+offsets[:,1]
        inbound=(gy>=0)&(gy<h)&(gx>=0)&(gx<w);gy=np.clip(gy,0,h-1);gx=np.clip(gx,0,w-1)
        valid=inbound&(m[gy,gx]==0);good=valid.any(axis=1)
        if good.any():
            vals=a[gy[good],gx[good]].astype(np.float32);vm=valid[good]
            if method=='Mean':v=(vals*vm[:,:,None]).sum(axis=1)/vm.sum(axis=1)[:,None]
            else:
                vals[~vm]=np.nan;v=np.nanmedian(vals,axis=1)
            out[yy[good],xx[good]]=np.clip(np.rint(v),0,255).astype(np.uint8);fallback[stage]=int(good.sum())
        remaining=remaining[~good]
    if len(remaining):
        valid=a[m==0]
        if len(valid):out[ys[remaining],xs[remaining]]=np.rint(np.median(valid,axis=0)).astype(np.uint8)
        fallback[3]=int(len(remaining))
    return out,fallback

# Source: earlier evaluation code of this project (unchanged logic).
# SHA-256 (complete source file): ba30acb9c76728c8920b01f744deff83d5cfdc93b0563113f43d7f486d9903f5
def repair(a,m): return cv2.inpaint(a,m,3,cv2.INPAINT_TELEA) if m.any() else a.copy()


def repair_image(image, mask, handling):
    """Adapter only: protocol H1/H2/H3 to unchanged thesis implementations."""
    if handling == 'H0':
        return image, None
    if handling == 'H3':
        return repair(image, (mask != 0).astype(np.uint8) * 255), None
    if handling in ('H1', 'H2'):
        return simple(image, mask, 'Mean' if handling == 'H1' else 'Median')
    raise ValueError(handling)
