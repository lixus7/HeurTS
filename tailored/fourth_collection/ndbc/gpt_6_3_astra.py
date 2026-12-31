"""Hourly NDBC significant wave height forecasts in metres."""
import numpy as np
import base


# Rough annual sea-state priors by exposure: typical height (m), log spread,
# and decay time (h). They are independent of the calendar month.
_REGIONS = (
    ("46005 46073 46083", 2.4, .45, 30),  # exposed northern Pacific
    ("46014 46028 46042", 1.9, .35, 36),  # central/northern California
    ("46069",             1.7, .32, 36),  # offshore southern California
    ("51101 51002 41041", 2.0, .25, 46),  # open ocean, trade winds
    ("41010 41047",       1.6, .40, 46),  # western Atlantic
    ("44011",             1.8, .48, 24),  # Georges Bank
    ("42001 42056",       1.2, .44, 32),  # Gulf and Caribbean
    ("42035 41004",       1.0, .48, 28),  # southern shelf
    ("46025",             1.0, .30, 28),  # Santa Monica Basin
    ("46077",             1.0, .60, 14),  # Shelikof Strait
    ("44007",              .75, .60, 18),  # coastal Maine
    ("46060 44020",        .50, .60, 14),  # bay / sound
    ("46088",              .20, .80,  9),  # sheltered strait
)
_PRIOR = {s: (level, spread, tau) for names, level, spread, tau in _REGIONS
          for s in names.split()}
_PROBS = np.arange(1, 10) / 10
_NORMAL = np.array([-1.28155, -.84162, -.52440, -.25335, 0.,
                    .25335, .52440, .84162, 1.28155])


def _memory(h, tau):
    # Two time scales give a smooth transition from a moving sea state
    # to the background. The slope response pulses briefly and then fades.
    fast = min(4., tau / 3)
    slow = np.exp(-h / tau)
    pulse = (slow - np.exp(-h / fast)) / (1 / fast - 1 / tau)
    return slow + pulse / tau, pulse


def _local(x, tail, center, rho):
    """Direct short-lead regressions of log changes, with a fixed level term."""
    # Only complete windows contribute, so gaps do not create spurious ramps.
    windows = np.lib.stride_tricks.sliding_window_view(x, 7 + len(rho))
    windows = windows[np.isfinite(windows).all(axis=1)]
    if len(windows) < 72:
        return None
    past = np.vstack((windows[:, :7], tail))
    changes = np.diff(past[:, [0, 2, 4, 5, 6]], axis=1)
    design = changes[:-1]
    expected = center + (windows[:, 6:7] - center) * rho
    target = windows[:, 7:] - expected
    penalty = np.diag(100 * np.mean(design**2, axis=0) + 1e-8)
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    residual = target - design @ coef
    point = center + (tail[-1] - center) * rho + changes[-1] @ coef
    return point + np.quantile(residual, _PROBS, axis=0)


def _forecast(y, H, start, name):
    level, spread, tau = _PRIOR[name]
    n = len(y)
    # Reuse the source calendar's annual log multiplier, in UTC.
    day = base._A._doy(start, 3600, np.arange(-n, H))
    season = base._A._season(base.CARD[name]["months"], day)
    good = np.flatnonzero(np.isfinite(y) & (y > 0))
    values = np.log(y[good]) - season[good]
    quantiles = np.quantile(values, _PROBS)
    sample_sd = values.std()

    # A calm or stormy fortnight alone gives a noisy background estimate.
    # As the history grows its contribution increases.
    weight = len(values) / (len(values) + 30 * 24)
    typical = .65 * values.mean() + .35 * quantiles[4]
    center = weight * typical + (1 - weight) * np.log(level)
    sigma = .5 * (sample_sd + spread)
    shape = .75 * _NORMAL + .25 * (quantiles - quantiles[4]) / max(.05, sample_sd)

    # Measure lead from the last actual reading, including any trailing gap.
    h = n - good[-1] + np.arange(H)
    tail = np.interp(good[-1] + np.arange(-6, 1), good, values)
    current = tail[-3:] @ np.array([.10, .25, .65])
    # The weighted times of these two averages are -0.45 h and -5 h.
    slope = (current - tail[:3].mean()) / 4.55
    rho, pulse = _memory(h, tau)
    point = center + rho * (current - center) + pulse * slope
    width = np.sqrt(sigma**2 * (1 - rho**2) + (.04 * rho)**2)
    q = point + shape[:, None] * width

    if h[0] < 24:
        x = np.full(n, np.nan)
        x[good] = values
        local = _local(x, tail, center, _memory(np.arange(1, 24), tau)[0])
        if local is not None:
            early = h[h < 24]
            mix = (1 - early / 24.)**2
            first_day = q[:, :len(early)]
            first_day += mix * (local[:, early - 1] - first_day)
    return np.exp(q + season[n:])


def predict(y, H, m, freq, start, name):
    try:
        history = np.asarray(y, dtype=float)
        valid = history[np.isfinite(history) & (history > 0)]
        if len(valid) >= 72 and np.ptp(valid) > 0:
            q = _forecast(history, H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
