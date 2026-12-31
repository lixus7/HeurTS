"""ETTh2: base + the seasonal swing it underestimates + slower drift back to the month mean for the low side."""
import numpy as np
import base

YEAR = 365.25
OT_AMP, OT_PEAK = 9.0, 205       # extra annual swing of oil temperature (deg C), hottest around 24 July
LOAD_AMP, LOAD_PEAK = 0.10, 20  # useful loads peak twice a year (mid-winter heating, mid-summer cooling)
VAR_AMP = 1.2                    # useless loads follow the useful ones, about a third of a MVar per MW
VAR = ('high useless load', 'middle useless load')
DEAD = 0.3                       # response left when the meter mostly reads exactly 0 (dead band of about 4.5 MVar)
PULL = {'low useful load': 0.6}    # its levels last for weeks; other series also dip in outages that do recover


def _fix(q, y, H, freq, start, name):
    y = np.asarray(y, float)
    if np.ptp(y[-24:]) == 0:     # meter stuck: no season in a frozen reading
        return q
    w = PULL.get(name, 0.0)
    if w and len(y) >= 168:      # base drifts back to the 30-day mean too fast
        p = q.mean(0)
        k = np.arange(H) // 24
        lev = (np.bincount(k, p) / np.bincount(k))[k]
        wk, mo = y[-168:].mean(), y.mean()
        back = (lev - wk) * (lev - mo) < 0     # only where base is drifting from last week toward the month
        q = q + w * np.where(back, wk - lev, 0.0)
    d = start.timetuple().tm_yday + (start.hour + np.arange(H)) / 24
    if name == 'oil temperature':
        g = np.cos(2 * np.pi * (d - OT_PEAK) / YEAR)
        q = q + OT_AMP * (g - g[0])
    elif name in VAR or name in ('high useful load', 'middle useful load'):
        g = np.cos(4 * np.pi * (d - LOAD_PEAK) / YEAR)
        g = g - g[0]
        if name in VAR:
            q = q + VAR_AMP * (DEAD if np.mean(y == 0) > 0.5 else 1.0) * g
        else:
            q = q * np.exp(LOAD_AMP * g)
    return q


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        r = np.sort(_fix(q, y, H, freq, start, name), 0)
        if r.shape == (9, H) and np.isfinite(r).all():
            return r
    except Exception:
        pass
    return q
