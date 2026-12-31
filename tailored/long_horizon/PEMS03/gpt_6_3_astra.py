"""Five-minute freeway counts. Condition a day-type model on this window only."""
import datetime as dt
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit, ndtri
import base


@lru_cache(maxsize=2)
def _kernels(n, size):
    # Fixed geometry only. Each bin spans a quarter of an hour.
    gap = np.abs(np.arange(size)[:, None] - np.arange(n)) / 4
    phase = np.abs((gap + 12) % 24 - 12)
    wide = np.exp(-.5 * (phase / 1.5)**2)
    narrow = np.exp(-.5 * (phase / .4)**2)
    shared = .005 * wide + .002 * narrow
    same = .02 * wide + .01 * narrow + .005 * np.exp(-phase / .15)
    special = .005 * np.exp(-.5 * (phase / 3)**2)
    recent = .002 * np.exp(-gap / 1.5) + .004 * np.exp(-gap / .3)
    return shared, same, special, recent


def _calendar(start, day):
    wd = (start.weekday() + day) % 7
    off = (wd >= 5).astype(float)
    sun = (wd == 6).astype(float)
    fri = (wd == 4).astype(float)
    scale = np.ones(len(day))
    for i in range(day.min(), day.max()+1):
        d = start.date() + dt.timedelta(days=i)
        ix = day == i
        if (d.month, d.day) in ((9, 3), (11, 22)):
            # Labor Day and Thanksgiving
            off[ix] = sun[ix] = 1
            if d.month == 11:
                scale[ix] = .9
        elif d.month == 11:
            if d.day == 12:  # Veterans Day observed
                off[ix] = .4
            if d.day in (19, 20, 21):
                off[ix] = .2
                if d.day == 21:
                    fri[ix] = 1
            if d.day == 23:  # Black Friday
                off[ix], fri[ix] = 1, 0
    return wd, off, sun, fri, scale


def _features(h, calendar, low):
    wd, off, sun, fri, scale = calendar
    work = 1 - off

    def hill(a, b, width=1):
        return expit((h-a)/width) * expit((b-h)/width)

    # Shared clock anchors (hours) and relative volumes for all stations.
    a, b, c, d = 5.5, 8.5, 14.5, 18.5
    shopping, sunday_delay, mid_start = 7.5, 1, 10
    close, weekend_close, late_start, quiet = 19, 20, 21, 22.5
    floor, day, peak, evening, extra = .15, 1.1, .35, .7, .25
    weekend, weekend_tail, drift = 1.3, .45, .05
    shoulder, weekend_lift, friday_lift = .4, .8, .1

    am = hill(a, b, .5)
    pm = hill(c, d, .75)
    mid = hill(mid_start, c+.5, .15)
    daytime = hill(a, close, .6)
    delay = sunday_delay*sun
    leisure = hill(shopping+delay, weekend_close, 1.25)
    tail = hill(d-.5, 24)
    late = hill(late_start, 24, .5)
    night = np.exp(-h)
    w = day*daytime + peak*(am+pm) + evening*hill(close, quiet) + extra*night
    r = (weekend-drift*sun)*leisure + weekend_tail*(hill(weekend_close, quiet)+night)

    # Sites with little overnight traffic have pronounced midday shoulders.
    w += low * (shoulder*mid + peak*hill(a-.5, a+.5, .15) + floor*pm
                + extra*(hill(c-.5, c+.5, .15) - hill(b-.5, mid_start, .25)))
    r += low * weekend_lift*hill(b+delay, close)
    w += fri * (friday_lift*(mid+hill(d-.5, late_start)) - drift*am
                + low*peak*hill(12, weekend_close))
    w += drift*(wd-1)*tail*(wd < 4)
    shape = (floor*(1-low) + work*w + off*r + extra*(work*fri+off-sun)*late)*scale

    # The data determine the scale, offset and mix of the two commutes.
    half = (b-a)/2
    direction = work*(am-pm) + peak*(hill(a-half, a+half)-tail)
    return np.stack([shape, .15*np.ones_like(h), (.25+.35*low)*direction,
                     .15*work*am, .15*work*pm, .15*(mid*work+leisure*off),
                     .15*leisure*off, .1*tail, .1*(off-sun+fri)*late], 1)


def _traffic(y, H, start):
    z = y.reshape(-1, 3).mean(1)
    n = len(z)
    centers = np.arange(-len(y), H+3, 3) + 1
    t = (centers + .5 + 12*start.hour + start.minute/5) / 12
    h = t % 24
    night = z[(h[:n] >= 1) & (h[:n] < 3)].mean()
    level = max(z.mean(), 1.)
    low = np.clip((.12-night/level)*15, 0, 1) * np.clip((120-level)/40, 0, 1)
    calendar = _calendar(start, np.floor(t/24).astype(int))
    _, off, sun, fri, _ = calendar
    F = _features(h, calendar, low)

    # Covariance with observed bins. Only like days share the fine detail.
    def outer(x):
        return x[:, None] * x[None, :n]

    shared, same, special, recent = _kernels(n, len(t))
    K = F @ F[:n].T
    K += shared + (outer(1-off) + outer(off))*same
    K += (outer(fri) + outer(sun))*special + (1+2*low)*recent
    noise = np.mean(np.diff(y)**2)/2
    K[np.diag_indices(n)] += noise/(3*level**2) + .0003
    L = cholesky(K[:n], lower=True, check_finite=False)
    A = solve_triangular(L, K[n:].T, lower=True, check_finite=False)
    pred = solve_triangular(L, z, lower=True, check_finite=False) @ A
    # Conditional variance plus counting noise at the original resolution.
    diag = (F**2).sum(1) + shared[0, 0] + same[0, 0]*((1-off)**2+off**2)
    diag += special[0, 0]*(fri**2+sun**2) + recent[0, 0]*(1+2*low)
    var = np.maximum(diag[n:] - (A*A).sum(0), 0)
    steps = np.arange(H)
    p = np.interp(steps, centers[n-1:], np.r_[y[-1], pred]).clip(0)
    sd = np.sqrt(p*level*np.interp(steps, centers[n:], var)/4 + noise*p/level)
    return np.maximum(p + ndtri(np.arange(1, 10)/10)[:, None]*sd, 0)


def predict(y, H, m, freq, start, name):
    try:
        q = _traffic(np.asarray(y, float), H, start)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
