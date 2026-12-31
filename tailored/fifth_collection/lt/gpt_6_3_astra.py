"""Seven-day forecasts of hourly temperature for Lithuanian stations (UTC)."""

import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _solar_cycle(days):
    """Zero-mean daily temperature profile near 55.3 N, 24 E."""
    # Approximate declination and equation of time. Civil clock changes do
    # not move the heating cycle on a UTC grid.
    g = 2 * np.pi * (days - 80) / 365.25
    orbit = 2 * np.pi * (days - 3) / 365.25
    dec = .409 * np.sin(g + .033 * (np.sin(orbit) - .97))
    eq = 9.87 * np.sin(2 * g) - 7.53 * np.cos(g) - 1.5 * np.sin(g)
    noon = 12 - 24 / 15 - eq / 60
    lat = np.deg2rad(55.3)
    half_day = 12 / np.pi * np.arccos(-np.tan(lat) * np.tan(dec))

    # Warming after sunrise, a lagged maximum, then slower cooling at night.
    t = (np.arange(24) - noon + half_day) % 24
    peak = half_day + 2.5
    dusk = 2 * half_day + 1.5
    rise = np.sin(np.pi / 2 * np.minimum(t / peak, 1) ** 1.45)
    fall = 1 - .55 * np.maximum(0, (t - peak) / (dusk - peak)) ** 1.5
    end = np.exp(-(24 - dusk) / 6)
    night = .45 * (np.exp(-(t - dusk) / 6) - end) / (1 - end)
    shape = np.where(t < peak, rise, np.where(t < dusk, fall, night))
    # Prior range scales with the sun's elevation at local noon.
    return (shape - shape.mean(axis=1, keepdims=True)) * 13 * np.cos(lat - dec) ** 1.3


def _spread(a, h, cold):
    # A three-day difference is less sensitive to slow seasonal drift.
    # Var(diff) = 2 * (1 - correlation) * Var(temperature anomaly).
    delta = (a[3:] - a[:-3])[-28:]
    recent = np.sqrt(np.mean(delta ** 2) / 1.65)
    prior = 2.6 + cold
    weight = len(delta) / (len(delta) + 56)
    scale = prior + weight * np.clip(recent - prior, -1.5, 1.5)

    # Extra nighttime dispersion, less pronounced in the darkest weeks.
    night = np.cos((h - 2) * np.pi / 12)
    scale *= 1 + .10 * night * (1 - .7 * cold) * (1 - np.exp(-h / 12))
    growth = np.sqrt(1 - np.exp(-h / (16 + 12 * cold)))
    return scale * growth * (1 - .3 * np.exp(-h / 3))


def _forecast(y, H, start, name):
    n = len(y) // 24
    days = start.timetuple().tm_yday - 1 + np.arange(-n, (H + 23) // 24)[:, None]
    h = np.arange(1, H + 1)
    # Reuse the station's annual curve from the supplied calendar.
    seasonal = base._A._season(base.CARD[name]['months'], days + np.arange(24) / 24)
    a = y[-24 * n:].reshape(n, 24) - seasonal[:n]
    future = seasonal[n:].ravel()[:H]
    cold = np.clip(-future.mean() / 7, 0, 1)

    # The calendar is centered on the year. Shrink the station estimate
    # toward a broad annual prior so a brief warm/cold spell won't set it.
    age = np.arange(n - 1, -1, -1)
    offset = np.clip(a.mean(axis=1) - 8., -6, 6)
    normal = 8. + .6 * np.average(offset, weights=np.exp(-age / 25))

    cycle = _solar_cycle(days)
    past = cycle[:n]
    gain = (past * a).sum(axis=1) / (past ** 2).sum(axis=1)
    weights = np.exp(-age / 12)
    cycle *= (10 + weights @ np.clip(gain, 0, 2)) / (10 + weights.sum())
    diurnal = cycle[n:].ravel()[:H]

    # The latest reading matters most overnight. The underlying air mass
    # persists longer than local departures from the daily profile.
    last = a[-1] - cycle[n - 1]
    now = last[-1]
    state = .4 * now + .6 * last.mean()
    fast = np.exp(-h / 8)
    slow = np.exp(-h / (40 + 18 * cold))
    median = future + diurnal + normal + (state - normal) * slow + (now - state) * fast
    slope = np.clip((now - last[-4]) / 3, -.7, .7)
    median += .6 * slope * h * np.exp(-h / 3)

    # A strong evening drop suggests clearer skies and a larger next swing.
    drop = last[11:15].mean() - last[-4:].mean()
    boost = .55 * np.clip(drop / np.ptp(cycle[n - 1]), -1, 1)
    median += boost * (diurnal - cycle[n - 1, -1] * fast) * np.exp(-h / 20)
    return median + _Z * _spread(a, h, cold)


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, dtype=float)
        good = np.flatnonzero(np.isfinite(x))
        if (start.hour == 0 and len(good) >= 5 * 24 and len(good) >= .9 * len(x)
                and good[-1] >= len(x) - 3 and np.ptp(x[good]) > 0):
            if len(good) != len(x):
                x = np.interp(np.arange(len(x)), good, x[good])
            q = _forecast(x, H, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
