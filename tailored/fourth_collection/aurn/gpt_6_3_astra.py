"""AURN hourly PM2.5. Model one station at a time, on the log scale."""
import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtri
import base


_PROBS = np.arange(1, 10) / 10
_NORMAL = ndtri(_PROBS)
_RURAL = {"HM", "LN", "YW"}
_OFFSET = 0.3  # Small offset in micrograms/m³ near the detection floor.


@lru_cache(maxsize=32)
def _calendar(start, n, H):
    london = ZoneInfo("Europe/London")
    origin = start.replace(tzinfo=dt.timezone.utc)
    local = [(origin + dt.timedelta(hours=i)).astimezone(london)
             for i in range(-n, H)]
    hour = np.array([d.hour for d in local])
    weekend = np.array([d.weekday() >= 5 or (d.month == 12 and d.day in (25, 26))
                        for d in local])
    # A smooth proxy for longer nights, flattening at the winter solstice.
    day = np.array([d.toordinal() for d in local])
    cold = np.cos((day - dt.date(start.year, 12, 21).toordinal()) * (2*np.pi/365.25))

    # Bonfire Night, adjacent displays and Diwali in the 2026 calendar.
    # Smoke builds in the evening and can linger after midnight.
    smoke = np.zeros(len(local))
    for date, strength in ((5, 1.), (6, .25), (7, .7), (8, .4)):
        lag = (day - dt.date(2026, 11, date).toordinal()) * 24 + hour - 20
        pulse = np.exp(-.5 * (lag / np.where(lag < 0, 1.8, 4.))**2)
        smoke += strength * np.where((lag >= -4) & (lag <= 12), pulse, 0.)
    return hour, weekend, cold, smoke


def _diurnal(x, hour, weekend, rural):
    """Shrink each station's smoothed hourly residuals toward a broad daily cycle."""
    n = len(x)
    ok = np.isfinite(x)
    filled = np.interp(np.arange(n), np.flatnonzero(ok), x[ok])
    trend = np.convolve(np.pad(filled, 12, mode="edge"), np.ones(25)/25, "valid")
    residual = x[ok] - trend[ok]
    scale = np.clip(np.std(residual), .15, .6)
    h = hour[:n][ok]
    counts = np.bincount(h, minlength=24)
    sums = np.bincount(h, np.clip(residual, -1.5*scale, 1.5*scale), minlength=24)

    def smooth(v):
        return (3*v + 2*(np.roll(v, 1) + np.roll(v, -1))
                + np.roll(v, 2) + np.roll(v, -2)) / 9

    data = smooth(sums) / np.maximum(smooth(counts), 1.)
    data -= data.mean()

    def peak(center, width):
        distance = (np.arange(24) - center + 12) % 24 - 12
        return np.exp(-.5 * (distance / width)**2)

    # Traffic, midday mixing, evening combustion. Less traffic at remote sites.
    work = .4*peak(8.5, 2) - .25*peak(14, 2) + .75*peak(20, 2.5)
    rest = .2*peak(9.5, 2) - .25*peak(14, 2) + .75*peak(20.5, 2.5)
    work -= work.mean()
    rest -= rest.mean()
    strength = scale * (.2 if rural else 1.)
    prior = strength * np.where(weekend, rest[hour], work[hour])
    weight = ok.sum() / (ok.sum() + 40*24)
    return prior + weight * (data - strength*(5*work + 2*rest)/7)[hour]


def _forecast(y, H, start, name):
    n = len(y)
    hour, weekend, cold, smoke = _calendar(start, n, H)
    rural = name in _RURAL
    x = np.log(np.maximum(y, 0.) + _OFFSET)
    i = np.flatnonzero(np.isfinite(x))
    # Scale the seasonal adjustment and fireworks uncertainty to this site.
    scale = np.clip(np.std(x[i]), .35, 1.)
    event = scale * (.15 if rural else 1.) * smoke
    # A display can straddle the forecast origin. Remove the expected smoke
    # from the last reading before propagating its remaining anomaly.
    ordinary = x - event[:n]
    cycle = _diurnal(ordinary, hour, weekend, rural)
    calendar = cycle + .45*scale*cold
    a = ordinary[i] - calendar[i]
    # Downweight display hours when estimating the ordinary background.
    weights = np.exp2((i - n)/(42*24)) / (1 + 4*event[i])
    order = np.argsort(a)
    w = weights[order]
    q = np.interp(_PROBS, (np.cumsum(w) - .5*w) / w.sum(), a[order])
    center = np.log(np.average(np.exp(np.clip(a, q[0], q[-1])), weights=weights))
    mu = .65*q[4] + .35*center
    # Short records can miss whole weather regimes. Stabilize noisy tail estimates.
    sigma = .5*np.std(a) + .5*np.log(2.)
    deviations = .45*(q - q[4]) + .55*sigma*_NORMAL

    # Time since the last valid measurement, including any trailing gap.
    t = np.arange(H) + n - i[-1]
    z = a[-1] - mu
    high = np.clip(z/sigma, 0., 1.)
    sustained = np.clip((np.median(a[-16:]) - mu)/sigma, 0., 1.)
    tau = 9 + high*(15 + 10*sustained)
    persistence = np.exp(-(t/tau)**(1 + .4*high))
    # A sudden local spike above the recent background dissipates faster.
    spike = max(0., z - max(1.5*sigma, np.median(a[-12:-3]) - mu + sigma))
    # Regional haze weakens the relative effect of local traffic and heating.
    change = cycle[n:] - cycle[i[-1]]
    state = persistence*(z - spike - .5*high*change) + np.exp(-t/5)*spike
    slope = np.clip(a[-1] - a[-2], -.3, .3) if i[-1]-i[-2] == 1 else 0.
    mid = calendar[n:] + mu + state + .15*slope*np.exp(-t/3)
    width = np.sqrt(-np.expm1(-t/9))
    log_q = mid + deviations[:, None]*width
    log_q += event[n:] * (1 + .55*width*_NORMAL[:, None])
    return np.maximum(np.exp(log_q) - _OFFSET, 0.)


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, dtype=float)
        good = np.isfinite(x)
        if good.sum() >= 48 and np.ptp(x[good]) > 0:
            q = _forecast(np.where(good, x, np.nan), H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
