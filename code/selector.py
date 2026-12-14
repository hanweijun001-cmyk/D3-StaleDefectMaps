"""Cheap mask statistics only. Rule frozen on validation data only."""
import argparse
import numpy as np

RULE_AMENDMENT = 'PROTOCOL.md Amendment 4 (2026-11-18)'


def mask_statistics(mask):
    import cv2
    binary = np.ascontiguousarray(mask != 0,dtype=np.uint8)
    if binary.ndim != 2:
        raise ValueError('Expected HxW mask')
    n,_,stats,_ = cv2.connectedComponentsWithStats(binary,connectivity=8)
    sizes = stats[1:,cv2.CC_STAT_AREA].astype(np.int64)
    return dict(height=mask.shape[0],width=mask.shape[1],coverage=float(binary.mean()),
                component_count=n-1,component_sizes=sizes.tolist(),
                mean_component_size=float(sizes.mean()) if len(sizes) else 0.,
                max_component_size=int(sizes.max()) if len(sizes) else 0,
                size_quantiles={str(q):float(np.quantile(sizes,q)) if len(sizes) else 0. for q in (.25,.5,.75,.9,.99)},
                # Amendment 4: any defect pixel at least 2 px inside the mask (survives 5x5 erosion).
                thick5=bool(cv2.erode(binary,np.ones((5,5),np.uint8)).any()))


def select_handling(statistics):
    """Frozen rule, PROTOCOL Amendment 4 (2026-11-18), chosen on val only.

    Mean-valid (H1) fills a defect from its border inwards, so its cost grows with defect
    THICKNESS; Telea (H3) is cheaper for thick defects. Accuracy of H1 and H3 was equal on val.
    """
    if statistics['coverage'] == 0:
        return 'H0'
    return 'H3' if statistics['thick5'] else 'H1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mask',help='Generated masks/*.npz file')
    p.add_argument('--output',required=True)
    a = p.parse_args()
    from study_io import write_json, HERE
    from pathlib import Path
    out = Path(a.output).resolve()
    if not out.is_relative_to(HERE):
        raise ValueError('Output must be inside code workdir')
    with np.load(a.mask,allow_pickle=False) as z:
        statistics = mask_statistics(z['repair_mask'])
    write_json(out,statistics)


if __name__ == '__main__':
    main()
