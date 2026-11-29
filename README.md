# Vibration Trend Classification and Onset Estimation

Pure Python 3.13 standard library, no dependencies.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Reads one JSON line per `.in` file (`{"timestamps": [...], "values": [...]}`)
and writes one JSON line per `.out` file with the same stem:
`{"label": ..., "onset_time": ...}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is `null` for `no_change` and
`insufficient_data`.

## Method

1. **Floor split** — inactive periods log low floor readings. The largest
   multiplicative gap in the sorted values separates the floor cluster
   from the active readings (the low cluster must be tight and genuinely
   low versus the active level).
2. **Insufficient data (rules A/B)** — fewer than 15 active readings, or
   the active span is under 14 days.
3. **Glitch removal** — a reading is a lone glitch only if it deviates
   more than 0.6 log from *both* immediate neighbours (so the middle of
   a short spike survives).
4. **Coarse model** — log values, 7-day bin medians, best 0/1/2-split
   constant model (least squares + BIC-style penalty, minimum level
   difference 0.12 log), then merge adjacent segments closer than 0.12.
5. **Spike detector** — strongest elevated run (bridges one
   below-threshold reading; span by bracketing interval; peak at least
   baseline + 0.50 log; recovery fraction at least 0.5). Decaying runs
   are restart transients, not spikes (robust trend slope < −0.08/day).
6. **Classification** — up-then-back with a real return is a spike
   (including partial recovery, where the peak stands far above the
   final level); an abrupt transition to a flat post level is a step;
   a long transition is a sustained rise when the total rise is at
   least 0.30 log, otherwise negligible drift. A small apparent step
   whose change is mostly within-segment drift is drift, not a step.
7. **Onsets** — walk back from the coarse boundary on the 3-median
   smoothed series to the last baseline reading; a noise cluster before
   an instant step is corrected by the abrupt jump itself; a rise's
   onset comes from the log-space line intersection with the baseline
   (raw readings and 3.5-day bin medians averaged); a spike's onset is
   its first elevated reading.
8. **Confirmation gates** — a change needs at least 6 pre-onset readings
   spanning 8 days and 7 post-onset readings spanning 12 days.
9. **Rule C** — a tail-only departure of 2–5 elevated readings whose
   midpoint is under 7 days before the last reading is
   `insufficient_data` (a lone glitch, restart transient, or return to
   an earlier high regime does not trigger it).

## Validation

- Kit dev examples: **8/8 pass** with the reference checker.
- Synthetic suite (44 cases: steps, rises, spikes, transients, duty
  cycles, floor gaps, rule-A/B/C, boundary onsets, cycles, heavy-tail
  noise): 43/44, 43/44, 41/44 across three random seeds. The only
  misses are rise onsets 4–9 days late on the slowest / noisiest rises
  (2x over 65 days, 0.18 log noise); labels are always correct.
- 30,000 readings run in ~0.25 s (limit 1.2 s/case).

Repository: https://github.com/ray5367/vibration-trend-classification-01.git
