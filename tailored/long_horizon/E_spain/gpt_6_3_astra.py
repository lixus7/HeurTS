"""Hourly Spanish demand on the date grid used by this series."""
import datetime as dt
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import stdtrit
import base


def calendar(start, n, H, name):
    # The index stays on UTC+1. Find the local day boundary BEFORE
    # interpreting the ambiguous dates. No hours are dropped or reordered.
    origin = start.date()
    t = np.arange(-n, H) + start.hour

    def change(year, month):
        last = dt.date(year, month, 31)
        sunday = (last - origin).days - (last.weekday() + 1) % 7
        return 24 * sunday + 2

    for y in range(origin.year - 1, origin.year + 2):
        t += (t >= change(y, 3)) & (t < change(y, 10))
    days, k = np.unique(t // 24, return_inverse=True)
    dates = []
    for j in days:
        d = origin + dt.timedelta(days=int(j))
        if d.day <= 12:
            d = d.replace(month=d.day, day=d.month)
        dates.append(d)

    w = np.array([d.weekday() for d in dates])
    sat, sun = (w == 5).astype(float), (w == 6).astype(float)
    extra = np.zeros(len(w))
    holidays = base.CARD[name]['days']
    special = np.array([d in holidays for d in dates])
    for i in np.flatnonzero(special):
        d = dates[i]
        p, adj = holidays[d]
        sat[i] = p[5] + (1 - p.sum()) * sat[i]
        sun[i] = p[6] + (1 - p.sum()) * sun[i]
        extra[i] = adj
        spring = d.month in (3, 4)
        if p[6] > .8:  # national holiday
            sun[i] = 1
        elif spring and p[6] > .4 and w[i] == 3:  # Holy Thursday
            sat[i], sun[i], extra[i] = 0, 1, 0
        elif spring and w[i] == 0 and d - dt.timedelta(days=1) in holidays:
            sat[i], extra[i] = 1, -.04
        elif spring and not p.any() and adj > -.08:
            extra[i] /= 2
        elif w[i] < 5 and adj < -.08 and not p.any():
            # Bridge days lose part of the working-day morning ramp.
            sat[i], extra[i] = .5, adj + .05
        elif d.month == 12 and d.day == 26 and w[i] == 0:
            sun[i], extra[i] = 1, -.04

    day = np.array([d.toordinal() for d in dates])
    z = np.array([(d - d.replace(month=1, day=1)).days for d in dates])
    return day, z, w, sat, sun, extra, special, k, t % 24


def forecast(y, H, start, name):
    n = len(y)
    d, z, w, s, u, extra, special, k, h = calendar(start, n, H, name)
    past, future = k[:n], k[n:]
    # Rough level in relative units. Re-estimate the MW scale each time.
    angle = 2 * np.pi / 365
    cold = np.maximum(np.cos(angle * (z - 9)), 0)**2
    hot = np.maximum(np.cos(angle * (z - 201)), 0)**3
    level = 94 + 13*cold + 12*hot - 3*((z >= 212) & (z < 235))
    mon, fri = (w == 0)*(1-s-u), (w == 4)*(1-s-u)
    level += 100*extra - 11*s - 18*u - 2*mon - fri
    scale = np.mean(y) / np.mean(level[past])

    # GP for 24-hour profiles. Partial pooling across related day types.
    def cov(x):
        return np.outer(x, x)

    shape = 25*cov(s + 1.5*u) + 4*(cov(s) + cov(u) + cov(mon) + cov(fri))
    shape += 4*cov((s+u)*(hot-cold)) + 16*(cov(cold) + cov(hot))
    shape += 4*np.cos(angle*np.subtract.outer(z, z)) + 9*np.diag(special)
    diff = np.subtract.outer(np.arange(24), np.arange(24))
    hour = np.exp(-.5*(diff/2)**2) + .1*np.eye(24)
    common = 400*hour
    # Shrink the day-average component of changes in shape.
    hour -= .9*cov(hour.mean(1))/hour.mean()

    # Slowly varying load and a faster residual. Use calendar distance,
    # including across gaps in the original index, with larger daytime swings.
    time = d[k]*24 + h
    g = np.arange(np.ptp(time) + 1)
    corr = 16*(1+g/36)*np.exp(-g/36) + 4*np.exp(-g/6)
    amp = 1 - .25*(1+hot[k])*np.cos((h-4)*np.pi/12)
    amp *= (.75 + .25*cold + .5*hot)[k]

    # Build only the history block of the profile covariance.
    count = past[-1]+1
    K = np.kron(shape[:count, :count], hour)
    K.reshape(count, 24, count, 24)[:] += common[:, None, :]
    idx = past*24 + h[:n]
    if idx[-1] - idx[0] == n-1:
        sl = slice(idx[0], idx[0]+n)
        K = K[sl, sl].copy()
    else:  # missing or repeated hour at a clock change
        K = K[np.ix_(idx, idx)]
    gap = np.abs(time[:n, None] - time[:n])
    drift = corr[gap]
    drift *= amp[:n]
    drift *= amp[:n, None]
    K += drift
    K.flat[::n+1] += 1 + 4*special[past]
    L = cho_factor(K.T, overwrite_a=True, check_finite=False)
    a = cho_solve(L, y/scale - level[past], check_finite=False)

    weights = np.zeros((len(d), 24))
    np.add.at(weights, (past, h[:n]), a)
    profiles = shape @ weights @ hour + weights.sum(0) @ common
    gap = np.abs(time[n:, None] - time[:n])
    local = amp[n:] * (corr[gap] @ (a*amp[:n]))
    mean = level[future] + profiles[future, h[n:]] + local

    # Approximate uncertainty using the nearest observed time, plus extra
    # holiday variation. Standardized Student t allows heavier tails.
    rho = corr[gap.min(1)] / corr[0]
    var = 1 + 9*special[future] + corr[0]*amp[n:]**2*(1-rho**2)
    q = stdtrit(4, np.arange(1, 10)/10) / np.sqrt(2)
    return scale * (mean + q[:, None]*np.sqrt(var))


def predict(y, H, m, freq, start, name):
    try:
        out = forecast(np.asarray(y, float), H, start, name)
        if out.shape == (9, H) and np.isfinite(out).all() and (np.diff(out, axis=0) >= 0).all():
            return out
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
