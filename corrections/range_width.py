"""Recalibrate intraday deciles without moving the median."""
import numpy as np

REVERT = True
ENVELOPE = True
GROW = True
PROB = np.arange(1, 10)[:, None] / 10
EPS = 1.e-10


def _bound(p, center):
    """Closest ordered quantiles with the prescribed median."""
    return np.vstack((np.minimum(p[:4], center), center,
                      np.maximum(p[5:], center)))


def _revert(x, q, m, h):
    # Remove repeatable cycles. Subtract the expected noise power of a
    # sample mean before using its variance as evidence for a pattern.
    n = x.size
    u = x - x.mean()
    mu = np.full(h.size, x.mean())
    # Reliability is measured by agreement between different cycles.
    power = 0.
    for k in (m, 7*m):
        rows = n // k
        if rows < 3:
            continue
        profile = u[-rows*k:].reshape(rows, k).mean(0)
        ratio = profile.var() / (u.var() + EPS)
        keep = max(0., (rows - 1/(ratio + EPS)) / (rows - 1))
        power = max(power, ratio * keep)
        if power >= 1/3:
            return q
        u -= keep * profile[(np.arange(n) - n) % k]
        mu += keep * profile[(h-1) % k]

    sd = u.std() + EPS
    # Estimate absolute differences on a geometric grid of leads. Require
    # substantial movement both over this lead and between successive days.
    lags = np.unique(np.r_[2**np.arange(int(np.log2(n//4))+1), n//4])
    scales = np.array([np.mean(abs(u[k:]-u[:-k])) for k in lags])
    relative = np.interp(h, lags, scales) / sd
    relative = np.minimum(relative, 2 * np.mean(abs(u[m:] - u[:-m])) / sd)
    weight = np.minimum(1., relative)**2 * (1 - 3*power) * h / (h + n/10)
    weight *= np.minimum(1., (q[8] - q[0])/(2*sd))**2
    target = mu + np.quantile(u, PROB)
    # Project onto the fixed-median constraint only after mixing.
    return _bound(q + weight * (target - q), q[4])


def _smooth(z, r):
    if not r:
        return z
    c = np.cumsum(np.pad(z, (r+1, r), mode='wrap'))
    return (c[2*r+1:] - c[:-2*r-1]) / (2*r+1)


def _envelope(x, q, m, h):
    # Repeated long nights near a floor and a single active part of the day.
    x = x[-28*m:]
    n = x.size
    low = x.min()
    x = x - low
    off = x < .01
    j = (np.arange(n)-n) % m
    rate = np.bincount(j, off) / np.bincount(j)
    dark, light = np.mean(rate > .8), np.mean(rate < .2)
    transitions = np.mean(off[1:] & ~off[:-1]) * m
    gate = min(1., (dark-.3)*8, light*5, 2-transitions)
    if gate <= 0:
        return q
    sky = np.zeros(m)
    np.maximum.at(sky, j, x)
    sky = _smooth(sky, m//24)
    use = sky[j] > .3*sky.max()
    if not use.any():
        return q
    intensity = np.quantile(x[use]/sky[j[use]], PROB)
    days = n/m
    cap = sky[(h-1) % m]
    # Under clouds, only temper overstated output. Allow one day of
    # diffuse intensity, with the finite-sample uniform maximum correction.
    diffuse = _bound(low + PROB*cap*(1+1/days), q[4])
    capped = np.minimum(q, low + intensity*cap)
    target = _bound(capped + (diffuse - capped) / days, q[4])
    return q + .75 * gate * np.minimum(1, 2*h/m) * (target - q)


def _grow(x, q, m, h):
    """Add only the weekly dispersion that repeats across two blocks."""
    days = len(x)//m
    if days < 28:
        return q
    rows = x[-days*m:].reshape(days, m)

    def excess(a):
        week = abs(a[7:] - a[:-7]).mean()
        day = abs(a[7:] - a[6:-1]).mean()
        return week - day

    t = days//2
    gain = min(excess(rows[:t]), excess(rows[-t:]))
    if gain <= 0:
        return q
    scale = min(.5, gain / ((q[8] - q[0]).mean() + EPS))
    extra = scale * np.minimum(1., h/(7*m))
    return q + .5 * extra * (q - q[::-1])


def adjust(y, q, H, m, freq):
    """Return ordered (9, H) deciles. Neither input array is modified."""
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    ok = np.isfinite(y)
    if not np.isfinite(q).all():
        fallback = y[ok][-1] if ok.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, fallback), axis=0)
    if H < 1 or m < 8 or len(y) < 2*m or ok.mean() < .75:
        return q
    # A period must be a day for the daily and weekly contrasts to apply.
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    per_day = {'H': 24, 'T': 1440, 'MIN': 1440, 'S': 86400, 'SEC': 86400}
    if m * int(f[:len(f)-len(unit)] or 1) != per_day.get(unit):
        return q
    with np.errstate(all='ignore'):
        x = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
        sd = x.std()
        if sd <= 0 or not np.isfinite(sd):
            return q
        loc = x.mean()
        x = (x-loc)/sd
        z = (q-loc)/sd
        if not np.isfinite(z).all():
            return q
        h = np.arange(1, H+1)
        p = z
        if REVERT and len(x) >= 4*m:
            p = _revert(x, p, m, h)
        if ENVELOPE:
            p = _envelope(x, p, m, h)
        if GROW:
            p = _grow(x, p, m, h)
        if p is z:
            return q
        out = q + (p-z)*sd
        if not np.isfinite(out).all():
            return q
        if y[ok].min() >= 0:
            out = np.maximum(out, 0.)
        return _bound(np.sort(out, axis=0), q[4])
