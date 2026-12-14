"""Reuse the weight-independent detection order for bootstrap AP."""

import numpy as np


def _replicated_indices(category, weights):
    if '_base_order' not in category:
        scores = category['scores']
        images = category['images']
        order = np.lexsort((category['pos'], images, -scores))
        ordered_scores = scores[order]
        ordered_images = images[order]
        left, right = ordered_scores[:-1], ordered_scores[1:]
        same_score = (left == right) | (np.isnan(left) & np.isnan(right))
        breaks = np.flatnonzero(~same_score | (ordered_images[:-1] != ordered_images[1:]))
        starts = np.r_[0, breaks + 1]
        sizes = np.diff(np.r_[starts, len(order)])
        category['_base_order'] = (order, starts, sizes, ordered_images[starts])

    order, starts, sizes, block_images = category['_base_order']
    copies = weights[block_images]
    if len(starts) == len(order):
        return np.repeat(order, copies)

    copy_starts = np.repeat(starts, copies)
    if not len(copy_starts):
        return copy_starts
    copy_sizes = np.repeat(sizes, copies)

    # Each copy walks a contiguous span of the base order. Encode that walk
    # as unit steps within copies and jumps at the copy boundaries.
    ends = np.cumsum(copy_sizes)
    offsets = np.ones(ends[-1], dtype=np.intp)
    offsets[0] = copy_starts[0]
    offsets[ends[:-1]] = copy_starts[1:] - copy_starts[:-1] - copy_sizes[:-1] + 1
    np.cumsum(offsets, out=offsets)
    return order[offsets]


def cached_ap_fast(cc, weights):
    """Compute the same interpolated AP as metrics_thesis.cached_ap."""
    result = []
    for cats in cc:
        values = []
        for category in cats:
            npig = int(category['ng'] @ weights)
            if not npig:
                continue
            if not len(category['scores']):
                values.append(0.)
                continue
            idx = _replicated_indices(category, weights)
            if not len(idx):
                values.append(0.)
                continue

            matches = category['tp']
            ignores = category['ignore']
            if '_identical_iou_rows' not in category:
                category['_identical_iou_rows'] = (
                    matches.shape[0] == ignores.shape[0] == 10
                    and np.all(matches == matches[:1])
                    and np.all(ignores == ignores[:1])
                )
            identical = category['_identical_iou_rows']
            rows = slice(1) if identical else slice(None)
            match = matches[rows, idx]
            ign = ignores[rows, idx]
            tp = np.cumsum(match & ~ign, axis=1, dtype=float)
            fp = np.cumsum(~match & ~ign, axis=1, dtype=float)
            recall = tp / npig
            prec = tp / (tp + fp + np.spacing(1))
            prec = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
            v = []
            for t in range(1 if identical else 10):
                j = np.searchsorted(recall[t], np.linspace(0, 1, 101), side='left')
                valid = j < len(idx)
                q = np.zeros(101)
                q[valid] = prec[t, j[valid]]
                v.append(q.mean())
            if identical:
                v *= 10
            values.append(float(np.mean(v)))
        result.append(float(np.mean(values) * 100) if values else np.nan)
    return np.array(result)


def install():
    """Patch both references to the original cache scorer."""
    import bootstrap
    import metrics_thesis

    metrics_thesis.cached_ap = cached_ap_fast
    bootstrap.cached_ap = cached_ap_fast
