"""Half-hourly regional PV generation, in UTC."""

import numpy as np
import base


_LEVELS = np.arange(1, 10) / 10


def _sun(start, steps, lat, lon):
    """Sine of solar elevation at the interval midpoint and at solar noon."""
    # PVLive's profiles line up with an end-of-interval timestamp.
    hour = start.hour + start.minute / 60 + 0.5 * steps - 0.25
    doy = start.timetuple().tm_yday - 1 + (hour - 12) / 24
    g = 2 * np.pi * doy / 365.25
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
           - 0.006758 * np.cos(2*g) + 0.000907 * np.sin(2*g)
           - 0.002697 * np.cos(3*g) + 0.001480 * np.sin(3*g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2*g) - 0.040849 * np.sin(2*g))
    angle = np.deg2rad(15 * (hour % 24 - 12) + lon + eot / 4)
    phi = np.deg2rad(lat)
    noon = np.cos(phi - dec)
    height = noon - np.cos(phi) * np.cos(dec) * (1 - np.cos(angle))
    return np.maximum(height, 0), noon


def _pv(y, H, start, name):
    # Pool several weeks of weather, keeping the solar angles relevant to winter.
    y = np.asarray(y, dtype=float)[-42 * 48:]
    n = len(y)
    height, noon = _sun(start, np.arange(-n, H), *base.CARD[str(name)]['sun'])
    x = height / noon

    # A tilted panel can still receive strong direct light at low solar noon.
    # Under cloud the typical output falls faster. Both taper near the horizon.
    bright = noon ** 0.75 * x ** (1.15 + 0.75 * (1 - x))
    typical = noon ** 1.5 * x ** (1.5 + 0.5 * (1 - x))

    # Avoid dividing by tiny solar factors at the daylight boundaries.
    ok = np.isfinite(y) & (x[:n] >= 0.5)
    if ok.sum() < 48:
        raise ValueError("Too few daytime readings")
    obs = np.maximum(y[ok], 0)
    direct = obs / bright[:n][ok]
    central = obs / typical[:n][ok]
    ceiling = np.quantile(direct, 0.95)
    if ceiling <= 0:
        raise ValueError("No usable bright periods")

    # Shrink the empirical quantiles towards a uniform range from zero to
    # the estimated bright-day level. Match both scales at historical noon.
    ref = np.mean(noon[:n][ok] ** 0.75)
    prior = ceiling * _LEVELS
    middle = (2 * prior / ref + np.quantile(central, _LEVELS)) / 3
    upper = (prior + 2 * np.quantile(direct, _LEVELS)) / 3
    mix = np.clip((_LEVELS - 0.5) / 0.4, 0, 1)
    q = np.outer((1 - mix) * middle, typical[n:]) + np.outer(mix * upper, bright[n:])
    return np.sort(q, axis=0)


def predict(y, H, m, freq, start, name):
    try:
        q = _pv(y, H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
