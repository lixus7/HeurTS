"""Daily ETT1 quantiles, in the supplied daily units."""
import numpy as np
import base


def _season(y, h, start, name, q):
    # Estimate seasonal changes locally. The absolute level shifts across years.
    y = y[-365:]
    t = np.arange(1 - len(y), h[-1] + 1)
    day = start.timetuple().tm_yday + t - 1
    if name == "oil temperature":
        # Annual cycle plus slow drift, with ridge shrinkage for short histories.
        x = -np.cos(2 * np.pi * (day - 14) / 365.25)
        X = np.column_stack((x, t / 365.25))[:len(y)]
        X -= X.mean(axis=0)
        A = X.T @ X / len(y) + np.diag([.01, .03])
        amplitude, drift = np.linalg.solve(A, X.T @ (y - y.mean()) / len(y))
        curve = .85 * max(amplitude, 0) * x + drift * t / 365.25
        window, mix, width = 49, .85, .8
    else:
        # Heating and cooling peaks, weaker response in mild weather.
        x = np.cos(4 * np.pi * (day - 18) / 365.25)
        curve = y[-90:].std() * (.5 * x + np.maximum(x, 0))
        window = 28 if name == "low useful load" else 21
        mix, width = .7, 1.

    z = y - curve[:len(y)]
    level = z[-window:].mean()
    center = curve[len(y):] + level + np.exp(-h / 2) * (z[-1] - level)
    spread = width * (q - q[4])
    if name == "low useful load":
        # Summer peaks can inflate the lower tail long after the peak.
        local = np.quantile(y[-window:], np.arange(1, 6) / 10)
        spread[:4] += .5 * np.maximum(
            (local[:4] - local[4])[:, None] - spread[:4], 0)
    return q[4] + mix * (center - q[4]) + spread


def _reactive(y, h, q):
    # Stay near the recent operating point. A large step can signal switching.
    diffs = np.abs(np.diff(y[-91:]))
    unit = diffs[:-1].mean()
    if unit == 0:
        return q
    # Discount observations preceding an abrupt step. Limit the long-run
    # center so a single extreme reading cannot set the whole month's level.
    jumps = np.clip((diffs[-21:][::-1] / unit - 3) / 2, 0, 1)
    weights = np.exp(-np.arange(len(y)) / 7)
    keep = np.cumprod(1 - jumps)
    weights[1:1 + len(keep)] *= keep
    weights[1 + len(keep):] *= keep[-1]
    level = np.average(y[::-1], weights=weights)
    level = np.clip(level, *np.quantile(y[-180:], [.1, .9]))
    center = level + np.exp(-h / 2) * (y[-1] - level)
    return q + .6 * (center - q[4])


def _low_reactive(y, h, q):
    # Estimate the duration scale of negative spells. Only completed spells
    # count, with two prior observations of four weeks for small samples.
    pos = y[y > 0]
    if len(pos) < 7:
        return q
    edges = np.diff(np.r_[0, y < 0, 0])
    runs = np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)
    age = 0
    if y[-1] < 0:
        age, runs = runs[-1], runs[:-1]
    tau = np.sqrt((runs @ runs + 2 * 28**2) / (len(runs) + 2))
    if age:
        # Conditional survival, given the current run has lasted 'age' days.
        p = np.exp((age / tau)**1.5 - ((age + h) / tau)**1.5)
    else:
        # From the positive state allow for a switch in the lower tail,
        # leaving extrapolation below the positive range to the base model.
        p = np.minimum(.1, np.mean(y < 0) * (1 - np.exp(-h / tau)))

    def empirical(v, a):
        return np.interp(a, np.linspace(0, 1, len(v)), np.sort(v))

    u = np.arange(1, 10)[:, None] / 10
    a = (u - p) / (1 - p)
    est = .6 * empirical(pos[-7:], a) + .4 * empirical(pos, a)
    if age:
        est = np.where(u <= p, empirical(y[-age:], u / p), est)
    return q + .7 * (est - q)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        ok = np.flatnonzero(np.isfinite(y))
        if len(ok) < 90:
            return q
        if len(ok) < len(y):
            y = np.interp(np.arange(len(y)), ok, y[ok])
        h = np.arange(1, H + 1)
        if name == "low useless load":
            out = _low_reactive(y, h, q)
        elif name in ("high useless load", "middle useless load"):
            out = _reactive(y, h, q)
        else:
            out = _season(y, h, start, name, q)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q
