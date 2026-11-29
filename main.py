"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]} and writes one JSON line per .out file
in MAKEFUN_OUTPUT_DIR (default /output): {"label": ..., "onset_time": ...}.

Method (stdlib only, deterministic):
  1. Split off low "floor" readings (inactive periods) from active readings
     using the largest multiplicative gap in the sorted values, with guards
     so a genuine step / spike / second operating level is never split.
  2. Rules A/B for insufficient_data (active count < 15, active span < 14d).
  3. Flag isolated glitches (deviate from both neighbours' medians).
  4. Coarse shape: 7-day binned medians of log-values, best 0/1/2-split model,
     adjacent segments merged when their levels differ by < 0.12 log.
  5. Dedicated spike detector on the cleaned series (short elevated run
     with a recovery).
  6. Classify (step / sustained_rise / spike_recovery / no_change), enforcing
     the confirmation gates (pre >= 6 readings spanning >= 10d, post >= 7
     spanning >= 14d); otherwise fall through to rule C.
  7. Rule C: tail-only departure of 2-5 elevated readings whose midpoint
     distance to the last active reading is < 7 days -> insufficient_data.
  8. Onset: walk back from the change boundary to the last baseline reading;
     onset is the midpoint to the next reading.
"""

import json
import math
import os


def med(a):
    s = sorted(a)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])


def quantile(a, q):
    s = sorted(a)
    if not s:
        return 0.0
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def mad(a, c=None):
    if not a:
        return 0.0
    if c is None:
        c = med(a)
    return med([abs(x - c) for x in a])


# ---------------------------------------------------------------- floor split

def floor_split(values, times):
    """Return a boolean list: True where the reading is active.

    Finds the largest multiplicative gap in the sorted values that looks
    like a sensor-floor gap (tight low cluster, genuinely low level) and
    splits there. Returns all-True when no floor cluster is found.
    """
    n = len(values)
    if n < 8:
        return [True] * n
    order = sorted(range(n), key=lambda i: values[i])
    sv = [values[i] for i in order]
    overall_med = med(sv)
    span = times[-1] - times[0] if n else 0.0
    best = None  # (gap_ratio, split_index)
    for i in range(2, n - 4):
        lo_v = sv[i]
        hi_v = sv[i + 1]
        if lo_v <= 0 or hi_v <= 0:
            continue
        ratio = hi_v / lo_v
        if ratio < 1.5:
            continue
        lower = sv[:i + 1]
        upper = sv[i + 1:]
        if len(lower) < 3 or len(upper) < 4:
            continue
        lo_med = med(lower)
        # lower cluster must be tight around its own median (a transient
        # ramp inside the low cluster is allowed, a wide rise is not)
        if lower[-1] > 6.0 * max(lo_med, 1e-12):
            continue
        # the floor must be genuinely low relative to the ACTIVE level
        # (not the overall median -- when the floor is the majority,
        # the overall median IS the floor and would block the split)
        if lo_med > 0.35 * med(upper):
            continue
        if lo_med > 0.15 and ratio < 20.0:
            continue
        lo_times = [times[j] for j in order[:i + 1]]
        hi_times = [times[j] for j in order[i + 1:]]
        interleave = (max(lo_times) > min(hi_times) + 0.10 * span and
                      min(lo_times) < max(hi_times) - 0.10 * span)
        if ratio < 6.0 and not interleave:
            continue
        if best is None or ratio > best[0]:
            best = (ratio, i)
    if best is None:
        return [True] * n
    cut = sv[best[1]]
    return [v > cut for v in values]


# ---------------------------------------------------------------- glitches

def flag_glitches(xs):
    """Flag isolated readings deviating strongly from both neighbours.

    xs: log-values of active readings in time order. Returns boolean list
    (True = keep). A step's first reading deviates from the past but not
    from the future, so it is kept; a lone glitch deviates from both.
    """
    n = len(xs)
    keep = [True] * n
    if n < 7:
        return keep
    for i in range(1, n - 1):
        # isolated only against the IMMEDIATE neighbours: a short spike's
        # middle readings have elevated neighbours, so they survive;
        # a 5-reading window median would call them glitches
        if abs(xs[i] - xs[i - 1]) > 0.6 and abs(xs[i] - xs[i + 1]) > 0.6 \
                and abs(xs[i - 1] - xs[i + 1]) <= 0.6:
            keep[i] = False
    return keep


# ---------------------------------------------------------------- binning

def bin_series(ts, xs, width=7.0):
    """Time bins of `width` days; returns (bin_time, bin_med, bin_n)."""
    if not ts:
        return [], [], []
    t0 = ts[0]
    bins = {}
    for t, x in zip(ts, xs):
        k = int((t - t0) // width)
        bins.setdefault(k, []).append(x)
    ks = sorted(bins)
    bt = [t0 + (k + 0.5) * width for k in ks]
    bm = [med(bins[k]) for k in ks]
    bn = [len(bins[k]) for k in ks]
    return bt, bm, bn


def ls_cost_splits(ys, max_splits=2, min_seg=2, min_diff=0.12):
    """Best 0/1/2-split constant models for a short series.

    Returns (n_splits, [boundary indices into ys], [segment levels]).
    Uses least-squares cost with prefix sums and a BIC-style penalty.
    """
    w = len(ys)
    if w < 2 * min_seg:
        return 0, [], [med(ys)] if ys else []
    pre = [0.0]
    pre2 = [0.0]
    for y in ys:
        pre.append(pre[-1] + y)
        pre2.append(pre2[-1] + y * y)

    def cost(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = pre[b] - pre[a]
        s2 = pre2[b] - pre2[a]
        c = s2 - s * s / m
        return c if c > 0.0 else 0.0

    total = cost(0, w)
    diffs = [abs(ys[i + 1] - ys[i]) for i in range(w - 1)]
    sig = med(diffs) / 0.6745 if diffs else 0.0
    if sig <= 0.0:
        sig = 0.05
    penalty = sig * sig * math.log(max(w, 3)) * 2.0

    best = (total, 0, [], [med(ys)])
    for k in range(min_seg, w - min_seg + 1):
        c = cost(0, k) + cost(k, w)
        if total - c > penalty:
            l0 = med(ys[:k])
            l1 = med(ys[k:])
            if abs(l1 - l0) >= min_diff and c < best[0]:
                best = (c, 1, [k], [l0, l1])
    for k1 in range(min_seg, w - 2 * min_seg + 1):
        for k2 in range(k1 + min_seg, w - min_seg + 1):
            c = cost(0, k1) + cost(k1, k2) + cost(k2, w)
            if total - c > 2.0 * penalty:
                l0 = med(ys[:k1])
                l1 = med(ys[k1:k2])
                l2 = med(ys[k2:])
                if (min(abs(l1 - l0), abs(l2 - l1)) >= 0.08
                        and max(l0, l1, l2) - min(l0, l1, l2) >= min_diff
                        and c < best[0]):
                    best = (c, 2, [k1, k2], [l0, l1, l2])
    return best[1], best[2], best[3]


def merge_segments(bounds, levels, bt, merge_diff=0.12):
    """Merge adjacent segments whose levels differ by < merge_diff.

    Returns (bounds, levels) with merged segment levels recomputed as the
    median of the merged bins (approximated by the level average weighted
    by segment length, here simply the median of the two levels).
    """
    if len(levels) <= 1:
        return bounds, levels
    b = list(bounds)
    lv = list(levels)
    i = 0
    while i + 1 < len(lv):
        if abs(lv[i + 1] - lv[i]) < merge_diff:
            lv[i:i + 2] = [0.5 * (lv[i] + lv[i + 1])]
            del b[i]
        else:
            i += 1
    return b, lv


def theil_sen_slope(ts, xs):
    """Robust slope via a fixed deterministic sample of pairs."""
    n = len(ts)
    if n < 4:
        return 0.0
    step = max(1, n // 60)
    idx = list(range(0, n, step))
    slopes = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            dt = ts[j] - ts[i]
            if dt > 1e-9:
                slopes.append((xs[j] - xs[i]) / dt)
    return med(slopes) if slopes else 0.0


# ---------------------------------------------------------------- spike

def find_spike(ts, xs):
    """Find a spike: elevated run then recovery, on cleaned log-values.

    Baseline is the 25th percentile (robust: elevated readings are a
    minority). Returns (onset_index, run_end_index) or None.
    """
    n = len(ts)
    if n < 12:
        return None
    base = quantile(xs, 0.25)
    thr = base + 0.35  # ~1.42x the baseline level
    best = None
    i = 0
    while i < n:
        if xs[i] > thr:
            j = i
            # bridge a single below-threshold reading inside the run
            # (one noisy dip must not split a spike in two)
            while j + 1 < n:
                if xs[j + 1] > thr:
                    j += 1
                elif j + 2 < n and xs[j + 2] > thr:
                    j += 2
                else:
                    break
            run_n = j - i + 1
            # the run's observable span is the bracketing interval
            # (previous to next reading), not just the elevated samples:
            # sparse sampling can leave a 2.5-day spike with readings
            # spanning under a day
            lo_t = ts[i - 1] if i > 0 else ts[i]
            hi_t = ts[j + 1] if j + 1 < n else ts[j]
            run_span = hi_t - lo_t
            if run_n >= 3 and run_span >= 1.5:
                k = j + 1
                rec = []
                while k < n and len(rec) < 8:
                    rec.append(xs[k])
                    k += 1
                if len(rec) >= 4:
                    rec_med = med(rec)
                    peak = max(xs[i:j + 1])
                    rec_frac = (peak - rec_med) / (peak - base) \
                        if peak > base else 0.0
                    # a decaying run is a restart transient, not a spike:
                    # a spike holds its level (or rises to a peak), a
                    # transient falls away steadily -- the robust trend
                    # slope separates them (transient ~-0.13/day, a real
                    # spike with a weekly cycle ~-0.04/day)
                    third = max(1, run_n // 3)
                    decay = (med(xs[i:i + third])
                             - med(xs[j - third + 1:j + 1]))
                    slope = theil_sen_slope(ts[i:j + 1], xs[i:j + 1])
                    # the peak must stand well clear of the threshold:
                    # cycle peaks + noise cluster just above it (0.36-0.44
                    # log); a real spike is >= ~1.65x the baseline
                    if rec_frac >= 0.5 and peak - base >= 0.50 \
                            and decay <= 0.30 and slope >= -0.08:
                        score = (peak - base) * math.sqrt(run_n)
                        if best is None or score > best[0]:
                            best = (score, i, j)
            i = j + 1
        else:
            i += 1
    if best is None:
        return None
    return (best[1], best[2])


# ---------------------------------------------------------------- onset

def smooth3(xs):
    n = len(xs)
    out = []
    for i in range(n):
        out.append(med(xs[max(0, i - 1):min(n, i + 2)]))
    return out


def refine_onset(ts, xs, k_bound, pre_level, pre_mad=None):
    """Walk back from a change boundary to the last baseline reading.

    The noise scale comes from the earliest readings (well before any
    change), so a slow rise does not inflate the threshold.
    """
    early = xs[:max(5, len(xs) // 4)]
    em = med(early)
    emad = mad(early, em)
    # tight: 1x MAD, not 2x -- a slow rise's early plateau sits only
    # ~0.15 log above baseline, and a loose threshold walks past it
    thr = pre_level + max(0.10, 1.0 * max(emad, 0.01))
    sm = smooth3(xs)
    j = k_bound - 1
    while j >= 0 and sm[j] > thr:
        j -= 1
    if j < 0:
        return ts[0]
    if j + 1 >= len(ts):
        return ts[-1]
    return 0.5 * (ts[j] + ts[j + 1])


def seg_rise(ts, xs, t0, t1):
    """Total log rise within [t0, t1] via a robust slope x span.

    Used to tell a slow drift (segments themselves slope upward) from
    an abrupt step (segments are flat, the change is all at the jump).
    """
    idx = [i for i in range(len(ts)) if t0 <= ts[i] <= t1]
    if len(idx) < 5:
        return 0.0
    sl = theil_sen_slope([ts[i] for i in idx], [xs[i] for i in idx])
    return sl * (ts[idx[-1]] - ts[idx[0]])


def transition_end(ts, xs, start_t, new_level, pre_level):
    """First time at/after start_t the smoothed series reaches the new level.

    Scans from the estimated onset, not from the coarse boundary bin --
    the coarse boundary can sit after a short ramp, and a post-ramp dip
    would then delay the crossing by days. (pre_level is accepted for
    call-site symmetry; the target is within 0.10 log of new_level.)
    """
    sm = smooth3(xs)
    i0 = next((i for i in range(len(ts)) if ts[i] >= start_t), 0)
    for i in range(i0, len(xs)):
        if sm[i] >= new_level - 0.10:
            return ts[i]
    return ts[-1]


def jump_correct(ts, xs, onset, te, lo, hi):
    """Move an onset to an abrupt jump, when the walk-back overshot.

    A noise cluster before an instant step makes the walk-back stop at
    the cluster's start. A genuine step jumps from near-baseline (<=30%
    of the way to the final level) to near-final (>=70%) in one smoothed
    step; a rise or a ramp never does that in a single step.
    """
    sm = smooth3(xs)
    i0 = next((i for i in range(len(ts)) if ts[i] >= onset), 0)
    i1 = next((i for i in range(len(ts)) if ts[i] >= te), len(ts) - 1)
    # a 1-day ramp spreads an instant step over two smoothed steps, so
    # check both 1-step and 2-step jumps (a rise never jumps this far);
    # only jumps that go from near-baseline (<=30% of the way) to
    # near-final (>=70%) qualify
    best = (0.0, None, 1)
    for steps, thresh in ((1, 0.30), (2, 0.50)):
        for i in range(i0, min(i1, len(sm) - steps)):
            d = sm[i + steps] - sm[i]
            if d <= thresh or d <= best[0]:
                continue
            if sm[i] > lo + 0.30 * (hi - lo):
                continue
            if sm[i + steps] < lo + 0.70 * (hi - lo):
                continue
            best = (d, i, steps)
    d, i, steps = best
    if i is None:
        return onset
    return 0.5 * (ts[i] + ts[i + steps])


def rise_onset(ts, xs, onset_wb, te, lo, t_start):
    """Onset of a sustained rise via the log-space line intersection.

    The walk-back is biased late for slow rises (threshold / slope), so
    fit a robust line to the rising portion [onset, transition_end] in
    log space and intersect it with the baseline. Two fits are averaged
    (raw readings, and 3.5-day bin medians which average out the noise)
    to cut the slope-estimation variance. Clamped so a wild
    extrapolation cannot move the onset before the pre-gate allows
    (series start + 10 days) or later than the walk-back estimate.
    """
    ests = []
    idx = [i for i in range(len(ts)) if onset_wb <= ts[i] <= te]
    if len(idx) >= 5:
        tt = [ts[i] for i in idx]
        yy = [xs[i] for i in idx]
        sl = theil_sen_slope(tt, yy)
        if abs(sl) > 1e-6:
            ic = med([y - sl * x for x, y in zip(tt, yy)])
            ests.append((lo - ic) / sl)
    bt, bm, _ = bin_series(ts, xs, 3.5)
    ii = [i for i in range(len(bt)) if onset_wb <= bt[i] <= te]
    if len(ii) >= 4:
        tt = [bt[i] for i in ii]
        yy = [bm[i] for i in ii]
        sl = theil_sen_slope(tt, yy)
        if abs(sl) > 1e-6:
            ic = med([y - sl * x for x, y in zip(tt, yy)])
            ests.append((lo - ic) / sl)
    if not ests:
        return onset_wb
    li = sum(ests) / len(ests)
    return min(max(li, t_start + 10.0), onset_wb)


# ---------------------------------------------------------------- rule C

def rule_c(ts_all, xs_all):
    """Tail-only departure of 2-5 elevated readings, midpoint < 7 days.

    ts_all/xs_all: active readings in log space (glitches included, so
    the time math uses the full active timestamps). Returns True when
    rule C fires (insufficient_data).
    """
    n = len(ts_all)
    if n < 15:
        return False
    half = max(5, n // 2)
    base = med(xs_all[:half])
    base_mad = mad(xs_all[:half], base)
    thr = base + max(0.15, 3.0 * max(base_mad, 0.02))
    k = n - 1
    while k >= 0 and xs_all[k] > thr:
        k -= 1
    tail_n = n - 1 - k
    if tail_n < 2 or tail_n > 5:
        return False
    first_tail_t = ts_all[k + 1]
    last_pre_t = ts_all[k]
    mid = 0.5 * (last_pre_t + first_tail_t)
    if ts_all[-1] - mid >= 7.0:
        return False
    # not a return to an earlier high regime: the tail level must exceed
    # every earlier level by a clear margin
    tail_level = med(xs_all[k + 1:])
    earlier_max = max(xs_all[:k + 1]) if k >= 0 else base
    if tail_level <= earlier_max + 0.05:
        return False
    return True


# ---------------------------------------------------------------- solve

def solve(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    act = floor_split(v, t)
    ta = [t[i] for i in range(n) if act[i]]
    va = [v[i] for i in range(n) if act[i]]
    if len(ta) < 15:  # rule A
        return "insufficient_data", None
    if ta[-1] - ta[0] < 14.0:  # rule B
        return "insufficient_data", None

    xs = [math.log(x) for x in va]
    keep = flag_glitches(xs)
    tc = [ta[i] for i in range(len(ta)) if keep[i]]
    xc = [xs[i] for i in range(len(ta)) if keep[i]]
    if len(tc) < 15:
        tc, xc = ta, xs

    base_med = med(xc)
    base_mad = mad(xc, base_med)

    bt, bm, bn = bin_series(tc, xc, 7.0)
    ns, bounds, levels = ls_cost_splits(bm)
    bounds, levels = merge_segments(bounds, levels, bt)

    spike = find_spike(tc, xc)

    def gates_ok(onset_t):
        pre = [i for i in range(len(tc)) if tc[i] < onset_t]
        post = [i for i in range(len(tc)) if tc[i] >= onset_t]
        if len(pre) < 6 or len(post) < 7:
            return False
        # the generator's confirmation gates use the TRUE onset (pre
        # span >= 10d, post span >= 14d); an estimate a couple of days
        # off must not fail a real change, so allow a small margin
        if len(pre) >= 2 and (tc[pre[-1]] - tc[pre[0]]) < 8.0:
            return False
        if len(post) >= 2 and (tc[post[-1]] - tc[post[0]]) < 12.0:
            return False
        return True

    label = None
    onset = None

    if len(levels) <= 1:
        lo = med(xc[:max(1, len(xc) // 5)])
        hi = med(xc[-max(1, len(xc) // 5):])
        if abs(hi - lo) >= 0.30:
            # a slow monotone rise with no flat pre-phase: force a split
            thr = lo + max(0.10, 3.0 * max(base_mad, 0.01))
            k = next((i for i in range(len(xc)) if xc[i] > thr), None)
            if k is not None:
                o = refine_onset(tc, xc, k, lo)
                if gates_ok(o):
                    label, onset = "sustained_rise", o
        if label is None:
            label = "no_change"
    else:
        k = bounds[0]
        l0 = levels[0]
        btime = bt[k]
        idx = next((i for i in range(len(tc)) if tc[i] >= btime),
                   len(tc) - 1)
        pre_mad = mad(xc[:max(1, idx)], l0) if idx > 0 else base_mad
        onset = refine_onset(tc, xc, idx, l0)
        first, last = levels[0], levels[-1]
        peak = max(levels)
        if peak - first >= 0.12 and last - first < 0.12:
            # up then (mostly) back: spike, if the return is real --
            # unless the elevated segment decays away (restart transient)
            rec_frac = ((peak - last) / (peak - first)
                        if peak > first else 0.0)
            decay = 0.0
            if len(bounds) >= 2:
                seg = [xc[i] for i in range(len(tc))
                       if bt[bounds[0]] <= tc[i] < bt[bounds[1]]]
                if len(seg) >= 6:
                    third = max(1, len(seg) // 3)
                    decay = med(seg[:third]) - med(seg[-third:])
            if decay > 0.30:
                cand = "no_change"
            elif rec_frac >= 0.5:
                cand = "spike_recovery"
            elif last - first >= 0.12:
                cand = "step_stable"
            else:
                cand = "no_change"
        elif last - first >= 0.12:
            # ends higher: step, sustained rise, or a spike that only
            # partly recovered (peak far above the final level, with a
            # substantial return from the peak)
            rec_frac = ((peak - last) / (peak - first)
                        if peak > first else 0.0)
            if peak - last >= 0.50 and rec_frac >= 0.5:
                cand = "spike_recovery"
            else:
                te = transition_end(tc, xc, onset, last, first)
                # a noise cluster before an instant step fools the walk-back
                onset = jump_correct(tc, xc, onset, te, first, last)
                te = transition_end(tc, xc, onset, last, first)
                dur = te - onset
                post = [xc[i] for i in range(len(tc)) if tc[i] >= te]
                post_change = 0.0
                if len(post) >= 6:
                    third = max(1, len(post) // 3)
                    post_change = med(post[-third:]) - med(post[:third])
                if dur > 7.0 or post_change > 0.15:
                    # a gradual climb is a rise only when it is substantial;
                    # a small slow creep is negligible drift
                    cand = ("sustained_rise" if last - first >= 0.30
                            else "no_change")
                    if cand == "sustained_rise":
                        onset = rise_onset(tc, xc, onset, te, first, tc[0])
                else:
                    # a slow drift can masquerade as a step when the total
                    # change is small (the onset and transition thresholds
                    # are crossed at nearly the same time): if most of the
                    # change is explained by within-segment drift rather
                    # than a jump at the boundary, it is drift, not a step
                    if last - first < 0.30:
                        pre = seg_rise(tc, xc, tc[0], bt[bounds[0]])
                        post = seg_rise(tc, xc, bt[bounds[-1]], tc[-1])
                        if pre + post >= 0.7 * (last - first):
                            cand = "no_change"
                        else:
                            cand = "step_stable"
                    else:
                        cand = "step_stable"
        else:
            cand = "no_change"
        if cand == "no_change":
            label = "no_change"
        elif gates_ok(onset):
            label, onset = cand, onset
        else:
            label, onset = None, None

    # spike detector overrides when the coarse model missed a short spike
    # (or mistook its slow baseline drift for a rise); the detector's
    # onset is the precise run start, so it also wins when the coarse
    # model already said spike but walked back to a noise bump
    if spike is not None and label in (None, "no_change", "step_stable",
                                       "sustained_rise", "spike_recovery"):
        si, _ = spike
        onset_s = tc[si]
        if gates_ok(onset_s):
            base = quantile(xc, 0.25)
            peak_v = max(xc[si:si + 12]) if si + 12 <= len(xc) \
                else max(xc[si:])
            spike_ratio = peak_v - base
            rise_ratio = levels[-1] - levels[0] if levels else 0.0
            if label == "step_stable":
                # only override a step if the tail really returns from
                # the peak (a partial recovery still counts: the tail
                # must be at least halfway back from the peak)
                tail = xc[si:]
                tail_med = med(tail[-max(1, len(tail) // 3):])
                tail_rec = ((peak_v - tail_med) / (peak_v - base)
                            if peak_v > base else 0.0)
                if tail_rec >= 0.5:
                    label, onset = "spike_recovery", onset_s
            elif label in (None, "no_change"):
                label, onset = "spike_recovery", onset_s
            elif label == "spike_recovery":
                # detector run is the precise spike start; only move the
                # onset when the coarse walk-back clearly landed elsewhere
                if abs(onset_s - onset) > 2.0:
                    onset = onset_s
            elif spike_ratio >= 0.59 and spike_ratio > rise_ratio:
                # peak >= ~1.8x baseline and bigger than the drift
                label, onset = "spike_recovery", onset_s

    if label is None:
        if rule_c(ta, [math.log(x) for x in va]):
            return "insufficient_data", None
        return "no_change", None

    if label == "no_change":
        # a tail-only departure hides in a series the coarse model calls
        # flat (the last bin's median barely moves with 2-5 readings)
        if rule_c(ta, [math.log(x) for x in va]):
            return "insufficient_data", None
        return "no_change", None
    if label == "insufficient_data":
        return label, None
    onset = min(max(onset, t[0]), t[-1])
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = solve(t, v)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
