"""Noise mitigation: a better estimate of the noiseless result from noisy measurements.

The circuit is not changed and no error is corrected. Each method only post-processes
the measured probabilities of the route bitstrings. noise.mitigated applies them in this
order, every one that fits the device:

  readout correction  FakeFez devices only (the only ones with readout errors): each
                      route qubit is read wrong with a known, calibrated probability e,
                      so the measured probabilities are multiplied by the inverse of
                      [[1 - e, e], [e, 1 - e]] for every qubit.
  ZNE                 zero-noise extrapolation, for every device that has a noisier
                      partner in the sweep (p and the next level, about 3p; FakeFez
                      ÷ 100 and ÷ 10). Running the same circuit with more noise stands
                      for gate folding on hardware. With E1 measured at lambda1 expected
                      errors and E2 at lambda2 = c * lambda1, Richardson extrapolation
                      to lambda = 0 gives  E0 = (c * E1 - E2) / (c - 1).
  post-selection      GM-QAOA only: keep only the measurements that are valid routes
                      (every row and column of the k x k grid holds one 1). Noise makes
                      invalid bitstrings; they are thrown away, and the rest is
                      renormalised. It costs shots: only the fraction "kept" is used.
                      (For Grover itself, a valid route is the answer it is asked to
                      find, so post-selecting it would be meaningless.)

Each method works on any gate noise; readout correction also needs readout errors.
None of them can bring back a result the noise has erased: with lambda expected errors
per run, the signal left is about e^-lambda, and recovering it needs about e^(2 lambda)
times more shots (see docs/mitigation.md).
"""
import numpy as np

from src.quantum import grover

READOUT, ZNE, POST_SELECTION = "readout correction", "ZNE", "post-selection"


def _clip(probabilities):
    """Extrapolated or inverted probabilities can be slightly negative: clip them to 0
    and renormalise, as is usual for mitigated distributions."""
    p = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    total = p.sum()
    return p / total if total > 0 else p


def readout_correction(probabilities, errors):
    """Undo readout errors: route qubit i is read wrong with probability errors[i]
    (the inverse of noise.misread)."""
    n = len(errors)
    p = np.asarray(probabilities, dtype=float).reshape((2,) * n)
    for i, e in enumerate(errors):
        if e <= 0 or e >= 0.5:  # nothing to undo, or not invertible
            continue
        axis = n - 1 - i  # bit i of the index is axis n-1-i of the reshaped array
        p = ((1 - e) * p - e * np.flip(p, axis=axis)) / (1 - 2 * e)
    return _clip(p.reshape(-1))


def zne(probabilities, errors, louder, louder_errors):
    """Richardson extrapolation to zero noise from two noise levels: probabilities at
    `errors` expected errors per run and `louder` at `louder_errors` (> errors)."""
    c = louder_errors / errors
    return _clip((c * np.asarray(probabilities) - np.asarray(louder)) / (c - 1))


def post_select(probabilities, k):
    """Keep only valid routes. Returns (probabilities, kept): kept is the fraction of
    measurements that were valid routes, i.e. that are used."""
    p = np.asarray(probabilities, dtype=float)
    valid = grover.valid_mask(k)
    kept = float(p[valid].sum())
    if kept <= 0:
        return p, 0.0
    return np.where(valid, p, 0.0) / kept, kept
