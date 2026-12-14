"""Score cluster bootstrap draws using cumulative counts at TP events."""

from collections import Counter

import numpy as np

from fast_ap import _replicated_indices


_RECALL = np.linspace(0, 1, 101)
_EPS = np.spacing(1)
_BATCH = 128
_EVENTS = 8192


def _group_weights(weights):
    """Images with equal weight columns can share one FP prefix curve."""
    groups = {}
    images = np.empty(weights.shape[1], dtype=np.intp)
    representatives = []
    for image, column in enumerate(weights.T):
        key = column.tobytes()
        group = groups.setdefault(key, len(groups))
        if group == len(representatives):
            representatives.append(image)
        images[image] = group
    return weights[:, representatives].astype(float), images


def _mixed_events(event_counts, block_tp, mixed, tp_rank, tp_positions,
                  block_fp_rank, fp_positions):
    """Enumerate potential TP copies in the same order as fast_ap."""
    blocks = np.repeat(np.arange(len(event_counts)), event_counts)
    event_starts = np.cumsum(event_counts) - event_counts
    event_offsets = np.arange(len(blocks)) - event_starts[blocks]
    mixed_events = mixed[blocks]
    copies = event_offsets // block_tp[blocks]
    local_tp = event_offsets % block_tp[blocks] + 1
    local_fp = np.zeros(len(blocks), dtype=np.intp)
    positions = tp_positions[tp_rank[blocks[mixed_events]] + local_tp[mixed_events] - 1]
    local_fp[mixed_events] = (np.searchsorted(fp_positions, positions)
                              - block_fp_rank[blocks[mixed_events]])
    return blocks, mixed_events, copies, local_tp, local_fp


def _row_ap(weights, npig, starts, ends, groups, positive, negative):
    tp_positions = np.flatnonzero(positive)
    if not len(tp_positions):
        return np.zeros(len(weights))

    # One entry per score/image block that contains at least one counted TP.
    block_ids, tp_rank, block_tp = np.unique(
        np.searchsorted(starts, tp_positions, side='right') - 1,
        return_index=True, return_counts=True,
    )
    max_copies = weights.max(axis=0).astype(np.int64)
    selected = max_copies[groups[starts[block_ids]]] != 0
    block_ids, tp_rank, block_tp = block_ids[selected], tp_rank[selected], block_tp[selected]
    if not len(block_ids):
        return np.zeros(len(weights))

    block_start = starts[block_ids]
    block_group = groups[block_start]
    fp_positions = np.flatnonzero(negative)
    block_fp_rank = np.searchsorted(fp_positions, block_start)
    block_fp = np.searchsorted(fp_positions, ends[block_ids]) - block_fp_rank
    mixed = block_fp != 0
    # With no counted FPs in a block, its last TP dominates every earlier
    # TP in that block for every recall threshold the block can reach.
    event_counts = np.where(mixed, block_tp * max_copies[block_group], 1)
    event_ends = np.r_[0, np.cumsum(event_counts)]
    max_events = max(_EVENTS, int(event_counts.max()))

    # Sort FP ranks by group once. Within each group, ranks stay increasing.
    fp_group = groups[fp_positions]
    fp_order = np.argsort(fp_group, kind='stable')
    fp_by_group = np.split(
        fp_positions[fp_order],
        np.cumsum(np.bincount(fp_group, minlength=weights.shape[1]))[:-1],
    )

    tp_by_group = np.zeros(weights.shape[1])
    np.add.at(tp_by_group, block_group, block_tp)
    remaining_tp = weights @ tp_by_group
    suffix = np.zeros(len(weights))
    q = np.zeros((len(weights), len(_RECALL)))

    # Carry the TP totals and precision envelope across block slabs from right
    # to left. An earlier slab overwrites lookups it can satisfy.
    right = len(block_start)
    while right:
        left = min(right - 1, np.searchsorted(event_ends, event_ends[right] - _EVENTS))
        slab = slice(left, right)
        fp_prefix = np.empty((weights.shape[1], right - left))
        for group, positions in enumerate(fp_by_group):
            fp_prefix[group] = np.searchsorted(positions, block_start[slab])

        has_mixed = np.any(mixed[slab])
        if has_mixed:
            blocks, is_mixed, copies, local_tp, local_fp = _mixed_events(
                event_counts[slab], block_tp[slab], mixed[slab], tp_rank[slab],
                tp_positions, block_fp_rank[slab], fp_positions,
            )

        # Bound event buffers even if one tied block exceeds the slab target.
        batch = max(1, _BATCH * _EVENTS // max_events)
        batch = min(_BATCH, batch)
        for first in range(0, len(weights), batch):
            rows = slice(first, first + batch)
            draw_weights = weights[rows]
            copies_per_block = draw_weights[:, block_group[slab]]
            weighted_tp = copies_per_block * block_tp[slab]
            tp_start = remaining_tp[rows, None] - np.cumsum(
                weighted_tp[:, ::-1], axis=1,
            )[:, ::-1]
            remaining_tp[rows] = tp_start[:, 0]
            tp = tp_start + weighted_tp
            fp = draw_weights @ fp_prefix
            valid_events = copies_per_block != 0

            if has_mixed:
                # Inactive copies keep recall at the end of their block,
                # making recall monotone even for draws with zero weight.
                event_weights = copies_per_block[:, blocks]
                valid_events = (copies < event_weights)
                completed = np.minimum(event_weights, copies)
                tp = np.where(
                    is_mixed,
                    tp_start[:, blocks] + completed * block_tp[slab][blocks]
                    + valid_events * local_tp,
                    tp[:, blocks],
                )
                fp = fp[:, blocks] + completed * block_fp[slab][blocks] + valid_events * local_fp

            recall = tp / npig[rows, None]
            precision = tp / (tp + fp + _EPS)
            precision[~valid_events] = 0.
            np.maximum.accumulate(precision[:, ::-1], axis=1, out=precision[:, ::-1])
            np.maximum(precision, suffix[rows, None], out=precision)
            suffix[rows] = precision[:, 0]

            for thresholds, row_recall, envelope in zip(q[rows], recall, precision):
                j = np.searchsorted(row_recall, _RECALL, side='left')
                valid = j < len(row_recall)
                thresholds[valid] = envelope[j[valid]]
        right = left

    return np.array([thresholds.mean() for thresholds in q])


def _identical_rows(matches, ignores):
    return (matches.shape[0] == ignores.shape[0] == 10
            and np.all(matches == matches[:1]) and np.all(ignores == ignores[:1]))


def _fallback_ap(category, weights, npig):
    """Run the v1 category calculation before the area mean and percent scaling."""
    idx = _replicated_indices(category, weights)
    if not len(idx):
        return 0.

    matches = category['tp']
    ignores = category['ignore']
    identical = _identical_rows(matches, ignores)
    values = []
    for row in range(1 if identical else 10):
        match = matches[row, idx]
        keep = ~ignores[row, idx]
        tp = np.cumsum(match & keep, dtype=float)
        fp = np.cumsum(~match & keep, dtype=float)
        recall = tp / int(npig)
        precision = tp / (tp + fp + _EPS)
        np.maximum.accumulate(precision[::-1], out=precision[::-1])
        j = np.searchsorted(recall, _RECALL, side='left')
        valid = j < len(idx)
        q = np.zeros(len(_RECALL))
        q[valid] = precision[j[valid]]
        values.append(q.mean())
    if identical:
        values *= 10
    return float(np.mean(values))


def _category_ap(category, weights, image_groups, original_weights, max_weight, fallback_counts):
    scores = category['scores']
    ng = category['ng']
    integer_ng = ng.dtype.kind in 'iu'
    if integer_ng and ng.dtype != np.dtype('uint64'):
        npig = original_weights @ ng
    else:
        npig = np.array([int(ng @ row) for row in original_weights])
    result = np.full(len(weights), np.nan)
    active = np.flatnonzero(npig)
    if not len(active):
        return result, npig != 0
    if not len(scores):
        result[active] = 0.
        return result, npig != 0

    reason = None
    if np.isnan(scores).any():
        reason = 'NaN scores'
    elif category['tp'].dtype != np.bool_ or category['ignore'].dtype != np.bool_:
        reason = 'non-boolean match or ignore flags'
    elif (np.any(ng < 0) or not integer_ng
          or max_weight * max(len(scores), sum(map(int, ng))) > 2**53):
        reason = 'counts outside exact nonnegative integer range'
    if reason is not None:
        if fallback_counts is not None:
            fallback_counts[reason] += 1
        for rep in active:
            result[rep] = _fallback_ap(category, original_weights[rep], npig[rep])
        return result, npig != 0

    images = category['images']
    order = np.lexsort((category['pos'], images, -scores))
    ranked_scores = scores[order]
    ranked_images = images[order]
    breaks = np.flatnonzero((ranked_scores[1:] != ranked_scores[:-1])
                            | (ranked_images[1:] != ranked_images[:-1])) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(order)]
    groups = image_groups[ranked_images]

    matches = category['tp']
    ignores = category['ignore']
    identical = _identical_rows(matches, ignores)
    draw_weights = weights[active]
    positives = npig[active]
    values = []
    for row in range(1 if identical else 10):
        keep = ~ignores[row, order]
        matched = matches[row, order]
        values.append(_row_ap(draw_weights, positives, starts, ends, groups,
                              matched & keep, ~matched & keep))
    if identical:
        values *= 10
    result[active] = [float(np.mean(list(map(float, rows)))) for rows in zip(*values)]
    return result, npig != 0


def score_all(item, weights_matrix, *, fallback_counts: Counter | None = None) -> np.ndarray:
    """Return AP, APs, and AP50 for each draw. Optionally count fallback categories."""
    count = len(weights_matrix)
    result = np.empty((count, 3), dtype=np.float64)
    if not count:
        return result
    if np.any(weights_matrix < 0):
        raise ValueError('Bootstrap weights must be nonnegative')
    max_weight = int(weights_matrix.max(initial=0))
    weights, image_groups = _group_weights(weights_matrix)
    for column, categories in enumerate([*item['cc'], *item['cc50']]):
        scored = [_category_ap(category, weights, image_groups, weights_matrix, max_weight,
                               fallback_counts) for category in categories]
        for rep in range(count):
            values = [float(ap[rep]) for ap, present in scored if present[rep]]
            result[rep, column] = float(np.mean(values) * 100) if values else np.nan
    return result
