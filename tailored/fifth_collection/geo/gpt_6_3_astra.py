"""Seven-day forecasts of 10-minute Austrian station temperatures, in UTC."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri

import base


# Approximate town elevations (m) for the lapse-rate prior.
_ELEVATION = {
    '1': 780, '23': 280, '50': 785, '71': 1050, '95': 460,
    '121': 1330, '146': 1100, '167': 680, '221': 180, '2602': 155,
    '4611': 450, '5882': 220, '7110': 610, '9110': 590, '10500': 990,
    '11706': 1180, '12530': 600, '14103': 570, '15210': 1200,
    '16411': 725, '17701': 1380, '19711': 1050, '21300': 555,
}
_Z = ndtri(np.arange(1, 10) / 10)[:, None]
_HOUR = np.arange(144) / 6


def _profile(x, dates, weights):
    # Relative solar geometry at 47.5 N. The station's own curve captures
    # its longitude and local shading, so only changes in timing matter.
    lat = np.deg2rad(47.5)
    angle = 2 * np.pi * (dates - 80) / 365.25
    decl = .409 * np.sin(angle)
    noon_sun = np.cos(lat - decl)
    length = 24 / np.pi * np.arccos(-np.tan(lat) * np.tan(decl))
    clock = -(9.87 * np.sin(2 * angle) - 7.53 * np.cos(angle)
              - 1.5 * np.sin(angle)) / 60
    mid = len(x) + 3
    ref = length[mid]
    amplitude = (noon_sun / noon_sun[mid]) ** 1.1
    shape = np.zeros(144)
    for j, row in enumerate(x):
        # Map dawn and sunset in the forecast week to the historical day.
        delta = (length[j] - ref) / 2
        shift = np.interp(_HOUR, [0, 11 - ref / 2, 12, 11 + ref / 2, 24],
                          [0, -delta, 0, delta, 0])
        aligned = np.interp(_HOUR + shift + clock[j] - clock[mid],
                            _HOUR, row, period=24)
        shape += weights[j] * (aligned - aligned.mean()) / amplitude[j]
    return gaussian_filter1d(shape / weights.sum(), 2.5, mode='wrap'), amplitude, ref


def _forecast(y, start, name):
    n = len(y) // 144
    x = np.asarray(y[-n * 144:], dtype=float).reshape(n, 144)
    valid = np.isfinite(x)
    use = valid.mean(axis=1) >= .9
    if use.sum() < 7 or not use[-2:].all() or not valid[-1, -3:].all():
        raise ValueError('Insufficient recent observations')
    if np.ptp(x[-1, valid[-1]]) == 0:
        raise ValueError('Constant readings')
    if not valid.all():
        x = np.interp(np.arange(x.size), np.flatnonzero(valid), x[valid]).reshape(x.shape)

    days = np.arange(-n, 7)
    dates = start.timetuple().tm_yday - 1 + days
    # Use the supplied calendar, allowing for the large continental range.
    # Interpolate between daily values to avoid a step at midnight UTC.
    season = 1.1 * base._A._season(base.CARD[name]['months'], np.r_[dates, dates[-1] + 1])
    season = season[:-1, None] + np.diff(season)[:, None] * (_HOUR / 24)
    adjusted = x - season[:n]
    prior = 12.2 - .005 * _ELEVATION[name]
    # Serially correlated weather means a short record has few independent days.
    weight = 1 / (1 + np.sqrt(use.sum() / 40))
    level = weight * prior + (1 - weight) * adjusted[use].mean()

    shape, amp, length = _profile(adjusted, dates, use * np.exp(days[:n] / 21))
    amplitude = np.interp(np.arange(len(days) * 144) / 144, np.arange(len(days)) + .5, amp)
    cycle = amplitude.reshape(-1, 144) * shape
    residual = adjusted - level - cycle[:n]
    # Warm afternoons and warm nights need not coincide under clear skies.
    # Blend the previous day's daytime anomaly with recent air temperature.
    air = .5 * residual[-1, 90:].mean() + .5 * residual[-2:].mean()
    afternoon = residual[-1, 60:96].mean()
    sunrise = 11 - length / 2
    light = np.clip((_HOUR - sunrise) / (.33 * length), 0, 1)
    light *= np.clip((12.5 + length / 2 - _HOUR) / (.38 * length), 0, 1)
    anomaly = air + .8 * light * (afternoon - air)
    lead = np.arange(1, 1009).reshape(7, 144) / 144
    median = level + season[n:] + cycle[n:]
    median += np.exp(-(lead + .25) / 2) * anomaly

    # At midnight use the measured temperature. Carry the local cooling
    # trend for a few hours, then blend out as solar heating takes over.
    last = .7 * x[-1, -1] + .3 * x[-1, -3:].mean()
    slope = x[-1, -6:].mean() - x[-1, -18:-12].mean()
    usual = shape[-6:].mean() - shape[-18:-12].mean()
    night = last + cycle[n] - cycle[n - 1, -1] + season[n] - season[n - 1, -1]
    night += .3 * np.clip(slope - usual, -2, 2) * (1 - np.exp(-_HOUR / 3))
    blend = np.clip((sunrise + 5 - _HOUR) / 5, 0, 1) * np.exp(-_HOUR / 36)
    median[0] += blend * (night - median[0])

    # Estimate the spread after accounting for the seasonal and daily
    # cycles. Stabilize with a weather-scale prior for short histories.
    scatter = np.std(residual[use][-42:], axis=0)
    scale = .7 * 3.4 + .3 * gaussian_filter1d(scatter, 9, mode='wrap')
    variance = (1 - np.exp(-1.25 * lead)) * (1 - .6 * np.exp(-8 * lead))
    sigma = np.sqrt(.01 + scale**2 * variance)
    return median.ravel() + _Z * sigma.ravel()


def predict(y, H, m, freq, start, name):
    try:
        if H == 1008 and m == 144 and start.hour == start.minute == 0 and len(y) >= 1008:
            q = _forecast(y, start, str(name))
            if q.shape == (9, H) and np.isfinite(q).all():
                return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
