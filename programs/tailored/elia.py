"""Solar power by region from Elia. All times are UTC and power is in MW."""
import datetime as dt

import numpy as np

import base


_Q = np.arange(1, 10)[:, None] / 10
_DAY = 96


def _sun(start, steps, name):
    """Position of the sun and relative clear-sky output at the middle of each quarter hour."""
    lat, lon = base.CARD[name]["sun"]
    lat = np.deg2rad(lat)
    t = (start - dt.datetime(start.year, 1, 1)).total_seconds() / 86400
    t = t + (steps + 0.5) / _DAY

    # Angle of the year, declination and equation of time (minutes). The longitude turns UTC into true local solar time.
    g = 2 * np.pi * (t - 0.5) / 365.25
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
           - 0.006758 * np.cos(2*g) + 0.000907 * np.sin(2*g)
           - 0.002697 * np.cos(3*g) + 0.001480 * np.sin(3*g))
    eq = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                   - 0.014615 * np.cos(2*g) - 0.040849 * np.sin(2*g))
    angle = np.deg2rad(360 * (t % 1 - 0.5) + lon + eq / 4)
    meridian = np.cos(dec) * np.cos(angle)
    height = np.maximum(np.sin(lat) * np.sin(dec) + np.cos(lat) * meridian, 0)
    south = np.sin(lat) * meridian - np.cos(lat) * np.sin(dec)
    noon = np.cos(lat - dec)

    # Roofs in a region face different ways. A tilted surface facing roughly south stands for direct light, and diffuse light is added.
    beam = np.maximum(height + 0.3 * south, 0) * np.exp(-0.18 / np.maximum(height, 0.001))
    clear = np.where(height > 0, 0.8 * beam + 0.2 * height**1.25, 0)
    return height, noon, clear


def _forecast(y, H, start, name):
    steps = np.arange(-len(y), H)
    height, noon, clear = _sun(start, steps, name)
    valid = np.isfinite(y)

    # Take the scale from the higher sun positions of the whole history, so that a cloudy week does not lower the estimated capacity.
    bright = valid & (height[:-H] > 0.20)
    if bright.sum() < 48:
        raise ValueError("insufficient daylight history")
    scale = np.quantile(y[bright] / clear[:-H][bright], 0.98)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid solar scale")

    # Avoid the tiny denominators near sunrise and sunset, and pool the clearness of all days and hours.
    use = valid & (height[:-H] > 0.12)
    k = np.clip(y[use] / (scale * clear[:-H][use]), 0, 1)
    weights = np.exp(steps[:-H][use] / (28 * _DAY))
    order = np.argsort(k)
    w = weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    empirical = np.interp(_Q[:, 0], cdf, k[order])[:, None]

    # Weather can last for several days. Shrinking towards a wide distribution reduces the effect of a run of clear or cloudy days.
    # With the noon sun at 30 degrees the prior is uniform. In winter the odds of clear air shrink with the sine of the noon height.
    factor = 2 * noon[-H:]
    prior = factor * _Q / (1 - _Q + factor * _Q)
    transmission = 0.75 * prior + 0.25 * empirical
    return transmission * scale * clear[-H:]


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
