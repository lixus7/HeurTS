"""Seven-day GFZ forecasts from solar rotation and short-term persistence."""
import numpy as np
import base


_PROBS = np.arange(1, 10) / 10
_STEPS = {"Ap": 1, "Cp": 0.1, "C9": 1}
_UPPER = {"Ap": 400, "Kp": 9, "Cp": 2.5, "C9": 9}


def _season(start, n, H, name):
    # Interpolate the source calendar's log ratios between mid-months.
    months = base.CARD[name]["months"]
    day = start.timetuple().tm_yday - 1 + np.arange(-n, H)
    return np.exp(np.interp(day, (np.arange(12) + 0.5) * 365.25 / 12,
                            months, period=365.25))


def _rotation(y, H, start, name):
    n = len(y)
    season = _season(start, n, H, name)
    ap = name in ("Ap", "ap30", "ap60")
    values = y / season[:n]
    if ap:
        values = np.log(values + 0.5)

    # Limit isolated storms in the predictors, but keep the full distribution
    # for the quantiles. Missing days contribute no anomaly, keeping phase.
    good = np.isfinite(values)
    obs = values[good]
    center = np.median(obs)
    sd = np.std(obs)
    if sd < 1e-8:
        raise ValueError("No variation")
    x = np.clip((values - center) / sd, -2, 2)
    x[~good] = 0

    # Previous solar rotation with allowance for slightly earlier arrival.
    i = np.arange(max(27, n - 54), n + H)
    template = 0.75 * x[i - 27] + 0.25 * x[i - 26]
    past = i[:-H]
    actual, reference = x[past], template[:-H]
    # Recent agreement, normalized by the energy of both sequences.
    valid = good[past] & good[past - 27] & good[past - 26]
    weights = np.exp2((past - n) / 21) * valid
    energy = weights @ (actual**2 + reference**2)
    match = 2 * (weights @ (actual * reference)) / (energy + 1e-9)
    strength = np.clip(0.25 + 0.75 * match, 0.25, 0.8)
    signal = strength * template[-H:]

    # Persistence acts on surprises relative to the rotation, for day one.
    residual = np.clip(actual[-2:] - strength * reference[-2:], -1, 1)
    if good[-1]:
        signal[0] += 0.5 * residual[-1] - 0.15 * residual[-2] * good[-2]

    # Narrow the empirical spread only when the predictors are available.
    future = i[-H:]
    available = 0.75 * good[future - 27] + 0.25 * good[future - 26]
    width = np.sqrt(1 - 0.8 * (strength * available)**2)
    if good[-1]:
        width[0] *= 0.9
    offsets = np.quantile(obs, _PROBS) - center
    q = center + sd * signal + offsets[:, None] * width
    if ap:
        q = np.exp(q) - 0.5
    q = np.clip(q * season[n:], 0, _UPPER.get(name, np.inf))
    if name in _STEPS:
        step = _STEPS[name]
        q = np.rint(q / step) * step
    return q


def predict(y, H, m, freq, start, name):
    """Return deciles, one column per UTC day."""
    try:
        data = np.asarray(y, dtype=float)
        if 1 <= H <= 26 and np.isfinite(data).sum() >= 40:
            q = _rotation(data, H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
