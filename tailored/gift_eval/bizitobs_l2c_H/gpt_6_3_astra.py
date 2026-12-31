"""Weekly process profiles for the seven hourly L2C series."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri
import base

Q = np.arange(1, 10) / 10
Z = ndtri(Q)[:, None]
WEEK = 168
WINDOW = 12


def _basis(dim):
    # Monday 00:00 is hour zero. dim0 resets on Sunday.
    t = np.arange(WEEK)
    if dim == 0:
        knots = [0, 6, 12, 24, 48, 66, 96, 120, 144]
        j = np.arange(len(knots))
        x = np.interp(t + .5, knots, j)
        ramps = np.maximum(1 - abs(x[:, None] - j[1:]), 0)
        ramps[t >= 144] = 0
        return ramps, None

    # Fit arrival rates through the rolling sum observation operator.
    if dim == 2:
        rate = np.clip((120 - t - .5) / 48, 0, 1)[:, None]
    else:
        early = [6, 12, 24] if dim == 6 else [5]
        breaks = [0, *early, 32, 80, 96, 108, 120]
        rate = np.diff((t[:, None] < breaks).astype(float), axis=1)
    # An hourly mean includes part of both adjacent arrival buckets.
    rate = (rate + np.roll(rate, 1, axis=0)) / 2
    return sum(np.roll(rate, j, axis=0) for j in range(WINDOW)), rate


def _fit(w, dim):
    X, rate = _basis(dim)
    ok = np.isfinite(w)
    a = np.where(ok, w, 0)
    wt = ok.astype(float)
    # Huber reweighting reduces the influence of stalls and catch-up spikes.
    for _ in range(5):
        gram = (X.T * wt.sum(0)) @ X
        beta = np.linalg.solve(gram, X.T @ (a * wt).sum(0)).clip(0)
        center = X @ beta
        if dim:
            scale = np.sqrt(center + 1)
        else:
            mad = np.nanmedian(abs(w[:, :144] - center[:144]))
            scale = max(mad / ndtri(.75), 1e-8)
        wt = ok * np.minimum(1, 1.5 * scale / np.maximum(abs(a - center), 1e-8))
    return center, None if rate is None else rate @ beta


def _level(w, c, y, p, idx):
    # Weekly ramp followed by a plateau. Carry the current offset only
    # within this week, with more persistence near the plateau.
    residual = abs(w - c)
    limit = np.nanquantile(residual[:, :144], .95)
    err = np.nanmean(np.minimum(residual, limit), axis=0)
    sd = gaussian_filter1d(err, 5, mode='nearest') * np.sqrt(np.pi / 2)
    sd[144:] = 0
    out = c[idx] + Z * sd[idx]
    if 0 < p < 144 and np.isfinite(y[-1]):
        n = min(144 - p, len(idx))
        if p >= 120:
            out[:, :n] = y[-1]
        else:
            tau = 8 if p < 48 else 24 if p < 96 else 120
            r = np.exp(-np.arange(1, n + 1) / tau)
            mid = c[p:p+n] + r * (y[-1] - c[p-1])
            out[:, :n] = mid + Z * sd[p:p+n] * np.sqrt(1 - r*r)
    return out


def _quantiles(mu, sd):
    # First-order skew correction for overdispersed counts.
    fano = sd**2 / np.maximum(mu, 1e-8)
    tilt = np.minimum(np.maximum(1, 2*fano - 1), sd) / 6
    return np.maximum(mu + Z*sd + (Z**2 - 1)*tilt, 0)


def _lag(w, flow):
    # Estimate the one-hour dependence of the incoming contributions.
    days = w[np.isfinite(w[:, :120]).all(axis=1), :120]
    dy = np.diff(days, axis=1, prepend=0)
    incoming = dy.reshape(len(days), 120 // WINDOW, WINDOW).cumsum(1).reshape(days.shape)
    resid = incoming - flow[:120]
    lim = 3 * np.sqrt(flow[:120] + 1)
    r = np.clip(resid, -lim, lim)
    return np.clip((r[:, 1:] * r[:, :-1]).sum() / max((r[:, :-1]**2).sum(), 1e-8), 0, 1)


def _counts(w, c, flow, y, p, idx):
    root = np.sqrt(c)
    err = np.nanmean(np.minimum(abs(w - c), 3*root), axis=0)
    local = gaussian_filter1d(err, 8) / np.maximum(gaussian_filter1d(root, 8), 1e-8)
    pooled = err.sum() / max(root.sum(), 1e-8)
    scale = np.sqrt(np.pi / 2) * (local + pooled) / 2
    # Allow for uncertainty in the estimated weekly profile.
    scale *= np.sqrt(1 + 1 / np.mean(np.isfinite(w).sum(0)))
    out = _quantiles(c[idx], (scale * root)[idx])

    # A zero observation clears the window. Recover the subsequent
    # contributions from z[t] = y[t] - y[t-1] + z[t-12].
    zeros = np.flatnonzero(y == 0)
    if not len(zeros) or not np.isfinite(y[zeros[-1]:]).all():
        return out
    n = min(WINDOW, len(idx))
    prefix = y[zeros[-1]:]
    dy = np.rint(np.diff(prefix) * WINDOW)
    dy = np.pad(dy, (WINDOW + (-len(dy)) % WINDOW, 0))
    z = dy.reshape(-1, WINDOW).cumsum(0).ravel() / WINDOW
    if z.min() < 0 or abs(z[-WINDOW:].sum() - y[-1]) > .01:
        return out
    left = y[-1] - np.cumsum(z[-WINDOW:])[:n]
    if p == 120:
        # Saturday opening hour usually finishes a fractional count.
        # Estimate any additional whole counts from previous Saturdays.
        frac = (-round(z.sum() * WINDOW) % WINDOW) / WINDOW
        # By Saturday 11:00 all Friday buckets have left the window.
        extra = np.floor(w[:, 120 + WINDOW - 1])
        extra = extra[np.isfinite(extra)]
        add = np.quantile(extra, Q, method='nearest') if len(extra) and z[-1] else np.zeros(9)
        out[:, :n] = left + frac + add[:, None]
    else:
        rate = flow[idx[:n]].cumsum()
        # Adjacent hourly means partially share the same arrivals.
        carry = _lag(w, flow) * (z[-1] - flow[p-1]) if 0 < p < 120 else 0
        new = _quantiles(np.maximum(0, rate + carry), np.sqrt(rate) * scale[idx[:n]])
        out[:, :n] = left + new
    return out


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, dtype=float)
        p = start.weekday() * 24 + start.hour
        idx = (p + np.arange(H)) % WEEK
        w = np.pad(x, ((p-len(x)) % WEEK, -p % WEEK),
                   constant_values=np.nan).reshape(-1, WEEK)
        if np.min(np.isfinite(w).sum(0)) < 2:
            raise ValueError("insufficient weeks")
        dim = int(name[-1])
        c, flow = _fit(w, dim)
        if dim == 0:
            q = _level(w, c, x, p, idx)
        else:
            q = _counts(w, c, flow, x, p, idx)
        if np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
