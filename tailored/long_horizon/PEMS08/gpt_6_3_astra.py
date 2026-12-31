"""Five-minute freeway counts. All level and shape estimates are local to y."""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve
from scipy.special import ndtri
import base


# Hand-drawn clock profiles. Zero is the overnight floor and one is midday.
def profile(d, h):
    midnight, dip, shoulder = .15, .1, .8
    low, evening, late, noon = .05, .75, .7, 1.06
    extra, step = .2, .04
    night = midnight + extra

    work = np.interp(h, [0, 2, 3, 4, 6, 8, 10, 13, 15, 18, 19.5, 22, 24],
                     [midnight, 0, 0, dip, shoulder, 1, 1-dip, 1,
                      1+midnight, 1+midnight, shoulder, .5, midnight])
    # Friday has a lunchtime uplift and a longer evening.
    fri = np.interp(h, [0, 3, 9, 11, 14, 16, 18, 20, 24],
                    [low, 0, 0, dip, dip, 0, 0, midnight, extra])
    work += np.where(d == 4, fri, (d-1.5)*step*np.clip((h-17)/3, 0, 1))

    sat = np.interp(h, [0, 2, 4, 5, 8, 10, 12, 16, 18, 20, 22, 24],
                    [night, low, low, dip, evening, 1-low, noon, noon,
                     1-low, evening, late, night])
    sun = np.interp(h, [0, 2, 4, 5, 7, 11, 13, 18, 21, 24],
                    [night, low, -low, 0, extra, 1-dip, noon, 1-dip,
                     evening, midnight])
    return np.where(d < 5, work, np.where(d == 5, sat, sun))


def bell(x):
    return np.exp(-.5*x*x)


@lru_cache(4)
def distances(n, length):
    # Only need history x (history + future) and the future diagonal.
    dt = np.arange(length)/4  # hours, at 15-minute resolution
    lag = abs(np.arange(n)[:, None] - np.arange(length))
    clock = abs((dt + 12) % 24 - 12)
    return [bell(x)[lag] for x in (clock/2, clock, clock*2, dt*2)]


@lru_cache(32)
def weights(start, size, H):
    # Each bin covers three consecutive observations. Include one extra
    # future bin when needed for interpolation at the right endpoint.
    t = np.arange(-size, H+1, 3) + 1.5 + start
    d, h = t//288 % 7, t%288 / 12
    n = size//3
    w = d < 5
    f = profile(d, h)

    # A station strong in one commute direction tends to be weaker
    # in the other. Weekend mornings carry less information about it.
    morning = bell((h-6)/2)
    bias = morning*np.where(w, 1, .2) - bell((h-20)/3)*np.where(w, .4, .2)
    bias -= .25*bell(h/1.5)

    # Gaussian process. The first terms let level, amplitude, commute
    # imbalance and weekend volume vary independently by station.
    def cross(x):
        return np.outer(x[:n], x)

    broad, hour, local, recent = distances(n, len(t))
    same = d[:n, None] == d
    weekday = cross(w)
    K = 256*(1 + cross(f)) + 25*cross(bias) + 4*cross(f*~w)
    # Shared smooth residuals by clock time. Within a day, allow
    # day-specific deviations and brief local disruptions as well.
    K += broad*(1 + 2*weekday + cross(~w) + same)
    K += local*(weekday + .5*cross(d < 4))
    K += 6*hour*cross(morning*w)
    K += same*cross(f) + recent
    K[np.arange(n), np.arange(n)] += 1
    A = solve(K[:, :n], K[:, n:], assume_a='pos', check_finite=False).T

    # Diagonal of the same covariance, including observation noise.
    diag = (256*(1+f*f) + 25*bias*bias + 4*(f*~w)**2 + f*f
            + 5 + 2*w + .5*(d < 4) + 6*(morning*w)**2)
    var = diag[n:] - (A*K[:, n:].T).sum(1)
    return A, np.sqrt(var)/16


def forecast(y, H, start):
    pos = start.weekday()*288 + start.hour*12 + start.minute//5
    A, s = weights(pos, len(y), H)
    p = A @ y.reshape(-1, 3).mean(1)
    x = np.arange(H)
    xp = np.arange(len(p))*3 + 1
    p = np.maximum(0, np.interp(x, xp, p))

    # Five-minute count noise plus uncertainty about the daily curve.
    noise = np.diff(y).std() / np.sqrt(2)
    scale = min(2*y.std(), 10*noise)
    spread = np.hypot(np.interp(x, xp, s)*scale, noise*np.sqrt(p/y.mean()))
    return p, spread


def predict(y, H, m, freq, start, name):
    try:
        y = np.asarray(y, float)
        # Avoid projecting ordinary peaks through a near-flat last six hours.
        if y[-72:].std() > .05*y.std():
            p, s = forecast(y, H, start)
            q = np.maximum(0, p + ndtri(np.arange(1, 10)/10)[:, None]*s)
            if np.isfinite(q).all():
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
