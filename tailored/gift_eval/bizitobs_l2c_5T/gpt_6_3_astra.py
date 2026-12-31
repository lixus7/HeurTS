import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import ndtr, ndtri
import base

D = 288
W = 7 * D
L = D // 2
Q = np.arange(1, 10)[:, None] / 10
Z = ndtri(Q)


def rates(a, p, i):
    # Redistribute batches over the preceding quiet period only for
    # estimating normal traffic. Expirations use the original timestamps.
    b = a.copy()
    if i in (1, 3, 4, 5):
        j = np.flatnonzero(a)
        gaps = np.diff(j)
        for k in np.flatnonzero((gaps > 60) & (gaps < 400)):
            left, right = j[k] + 1, j[k+1]
            end = right + (24 if i in (1, 3) else 1)
            if b[right:end].sum() >= 4:
                b[left:end] = b[left:end].mean()

    obs = np.roll(b.reshape(4, W).mean(0), p)[:5*D]
    day = (np.arange(5*D) + .5) / D
    if i == 2:
        # Nearly stationary input until Wednesday, fading to Friday night.
        shape = np.minimum(1, (5-day)/2)
        fitted = shape * (obs.sum() / shape.sum())
    else:
        knots = [0, 1.5, 3.75, 5]
        design = np.array([np.interp(day, knots, v) for v in np.eye(4)]).T
        fitted = design @ np.linalg.lstsq(design, obs, rcond=None)[0]
    return np.r_[np.maximum(fitted, 0), np.zeros(2*D)]


def delayed(mu, total, gap, missing, events, limit):
    # Mix ordinary processing, no release yet, and a batch still in the
    # window. A long silence is unlikely under ordinary Poisson arrivals.
    prob = 1 / (1 + events * np.exp(-missing))
    remaining = min(max(60, D + 24 - gap), limit)
    n = min(len(mu), remaining + L)
    h = np.arange(1, n+1)
    pending = prob * np.maximum(0, 1 - h / remaining)
    batch = prob * np.clip(1 - (h-L) / remaining, 0, 1) - pending
    ordinary = 1 - pending - batch
    m = mu[:n]
    b = total[:n] + missing
    sd = np.sqrt(1.8 * m + 1e-8)
    bs = np.sqrt(1.8 * b)
    # Discrete inverse of the mixture CDF.
    lo = np.zeros((9, n))
    hi = np.ceil(b + 6*bs)
    for _ in range(int(hi.max()).bit_length()):
        k = (lo + hi) // 2
        cdf = pending + ordinary*ndtr((k+.5-m)/sd) + batch*ndtr((k+.5-b)/bs)
        hi = np.where(cdf >= Q, k, hi)
        lo = np.where(cdf >= Q, lo, k+1)
    return hi


def counts(y, H, p, i):
    # Delta y[t] = a[t] - a[t-L]. Each residue class has quiet slots.
    a = np.diff(y[-4*W-1:]).reshape(-1, L).cumsum(0)
    a = (a - a.min(0)).ravel()
    if a[-L:].sum() != y[-1] or not a.any():
        raise ValueError("inconsistent rolling counts")
    h = np.arange(1, H+1)
    retained = y[-1] - np.cumsum(a[-L:])[np.minimum(h, L)-1]
    r = rates(a, p, i)
    future = r[(p+h-1) % W]
    total = np.r_[0, np.cumsum(future)]
    mu = np.maximum(0, total[1:] - total[np.maximum(0, h-L)])

    # Estimate excess variability from absolute errors of 12-hour totals.
    c = np.cumsum(np.tile(r, 2))
    expected = c[W:] - c[W-L:-L]
    active = expected > .2 * expected.max()
    history = np.roll(y[-4*W:], p).reshape(4, W)
    err = np.mean(np.abs(history[:, active] - expected[active]))
    scale = expected[active].mean()
    excess = np.clip(np.pi/2 * err**2 / scale - 1, 0, 4)
    phi = 1 + .7 * excess * mu / scale
    # Skew correction for a count distribution with variance phi * mu.
    q = mu + Z*np.sqrt(phi*mu) + (2*phi-1)*(Z**2-1)/6
    q = np.maximum(0, np.rint(q))
    if i in (1, 3, 4, 5) and p < 5*D:
        gap = min(p, len(a)-1-np.flatnonzero(a)[-1])
        missing = r[p-gap:p].sum()
        if missing > 2:
            limit = W if i == 5 else max(24, 5*D-p)
            batch = delayed(mu, total[1:], gap, missing, a.sum()/8, limit)
            q[:, :batch.shape[1]] = batch
    return retained + q


def level(y, H, p):
    # dim0 tends to level off, holds on Saturday and resets on Sunday.
    weeks = np.roll(y[-4*W:], p).reshape(4, W)[:, :6*D]
    smoothed = uniform_filter1d(weeks, L+1, axis=1, mode='nearest')
    low, mid, high = np.quantile(smoothed, [.1, .5, .9], axis=0)
    spread = uniform_filter1d((high-low)/2, D, mode='nearest')
    mid = np.r_[mid, np.zeros(D)]
    spread = np.r_[spread, np.zeros(D)]
    h = np.arange(1, H+1)
    j = (p+h-1) % W
    q = mid[j] + Z * spread[j] * 1.2
    same = p+h <= 6*D
    if 0 < p < 5*D:
        elapsed = np.minimum(h, 5*D-p)
        w = same * np.exp(-elapsed / (192 if p < 3*D else 2*D))
        center = mid[j] + w * (y[-1] - mid[p-1])
        q = center + (q - mid[j]) * np.sqrt(1 - w*w)

        # Sample increments from continuous stretches around this phase.
        offsets = np.arange(-72, 73, 6)
        offsets = offsets[(p+offsets > 0) & (p+offsets <= 5*D)]
        k = (len(y)-1 - W*np.arange(1, 5)[:, None] + offsets).ravel()
        k = k[k >= 0]
        step = np.minimum(elapsed, 192)
        diff = y[k[:, None]+step] - y[k, None]
        local = y[-1] + np.quantile(diff, Q.ravel(), axis=0)
        q += (local-q) * same * np.exp(-elapsed/72)
    elif 5*D <= p <= 6*D:
        q[:, same] = y[-1]
    return np.maximum(q, 0)


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, float)
        i = int(name[-1])
        p = start.weekday()*D + start.hour*12 + start.minute//5
        if len(x) > 4*W and np.isfinite(x).all():
            q = counts(x, H, p, i) if i else level(x, H, p)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
