"""Daily solar production. All fitted quantities are local to one station."""
import numpy as np
import base


def _envelope(y, phase, valid):
    # High-output days separate seasonal potential from cloud losses.
    # Solar declination proxy plus a lagged warm-season term for heat/haze.
    x = np.cos(phase)
    # A smooth onset, with the hottest weeks lagging the solstice.
    heat = np.maximum(np.cos(phase - 2*np.pi*35/365.25), 0)**1.25
    design = np.column_stack((np.ones_like(x), x, x*x, heat))
    X = design[:len(y)][valid]
    scale = np.max(y[valid])
    v = y[valid] / scale

    # Iteratively reweighted least squares for a smoothed upper quantile.
    tau = .95
    err = v - np.quantile(v, tau)
    ridge = np.diag([0., 2., 2., 2.])
    for _ in range(30):
        w = np.where(err < 0, 1-tau, tau) / np.maximum(np.abs(err), .005)
        W = X.T * w
        beta = np.linalg.solve(W @ X + ridge, W @ v)
        err = v - X @ beta
    level = design @ beta
    if np.min(level) <= 0:
        raise ValueError("invalid solar envelope")
    return level * scale


def _quantiles(values, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    p = (np.cumsum(w, axis=0) - .5*w) / w.sum(axis=0)
    levels = np.arange(1, 10) / 10
    return np.column_stack([np.interp(levels, u, v) for u in p.T])


def _solar(y, H, start, baseline):
    n = len(y)
    valid = np.isfinite(y)
    v = y[valid]
    if v.size < 180 or v.min() < 0 or np.ptp(v) == 0:
        return baseline
    day = start.timetuple().tm_yday + np.arange(-n, H)
    phase = 2*np.pi*(day - 172)/365.25
    sun = np.cos(phase)
    # Use the cool-season correction around and below equinox day length.
    width = .22
    cool = np.clip(.5 - sun[n:]/width, 0, 1)
    if not cool.any():
        return baseline

    potential = _envelope(y, phase, valid)
    ratio = y / potential[:n]
    distance = (sun[:n, None] - sun[None, n:]) / width
    weights = np.exp(-.5*distance**2)
    q = _quantiles(ratio[valid], weights[valid])

    # For tomorrow only, compare transitions after similarly bright days.
    pairs = valid[1:] & valid[:-1]
    if valid[-1] and pairs.any() and cool[0] > 0:
        similarity = np.exp(-.5*((ratio[:-1][pairs] - ratio[-1])/.08)**2)
        w = similarity * (weights[1:, 0][pairs] + .1)
        if w.sum() > 1:
            short = _quantiles(ratio[1:][pairs], w[:, None])
            q[:, :1] = .4*q[:, :1] + .6*short

    # Keep more of the baseline in the center than in the tails.
    blend = np.linspace(.6, .9, 5)[np.abs(np.arange(9) - 4), None]
    out = baseline + blend * cool * (q*potential[n:] - baseline)
    return np.sort(np.maximum(out, 0), axis=0)


def predict(y, H, m, freq, start, name):
    baseline = base.base(y, H, m, freq, start, name)
    try:
        q = _solar(np.asarray(y, dtype=float), H, start, baseline)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return baseline
