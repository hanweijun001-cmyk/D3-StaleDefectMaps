"""Once-per-camera repair policy for a defect-trained (T1) detector. PROTOCOL Amendment 8 (2026-11-23).

Frozen on val only (YOLOv8s T1 s42, defect seed 401). The camera's supplied defect mask is
summarised ONCE, offline, by its boundary-pixel density; no per-image work is added at run time.
    density <= BOUNDARY_THRESHOLD -> H0 (no repair)
    density >  BOUNDARY_THRESHOLD -> H4 (Amendment 4 rule: H1 or H3)
"""
import numpy as np

RULE_AMENDMENT = 'PROTOCOL.md Amendment 8 (2026-11-23)'
BOUNDARY_THRESHOLD = 0.0034


def boundary_density(mask):
    """Fraction of image pixels that are defect pixels removed by a 3x3 (8-neighbour) erosion."""
    import cv2
    b = np.ascontiguousarray(mask != 0, dtype=np.uint8)
    if b.ndim != 2:
        raise ValueError('Expected HxW mask')
    eroded = cv2.erode(b, np.ones((3, 3), np.uint8))
    return float(int(b.sum()) - int(eroded.sum())) / b.size


def camera_handling(density):
    return 'H0' if density <= BOUNDARY_THRESHOLD else 'H4'
