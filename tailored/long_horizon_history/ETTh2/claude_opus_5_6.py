"""ETTh2: base + what the same dates of last year say (one call to base, then level corrections only).
Oil temperature follows the weather: its daily level mostly returns to the normal of the date within one or two weeks.
Useful loads (and useless ones, per MW) move as the middle useful load did on the same dates last year.
Middle useful load had the same level in both years, so it is also pulled partly to its own normal of the date;
high = middle + low, so its normal is the middle one plus the recent gap between the two meters.
Low useless load is flat for weeks: part of the way back to its last days, away from the spring's far-off values.
Low useful load is left to base."""
import datetime as dt
import numpy as np
import base

HIGH, MID, OIL = 'high useful load', 'middle useful load', 'oil temperature'
VAR, LOWV = ('high useless load', 'middle useless load'), 'low useless load'
YEAR = 365.25
TAU = 7.0                          # days for the level to return to normal
KEEP = 0.3                         # share of the last 30 days' departure from normal that stays (oil)
PULL = {OIL: 1.0, MID: 0.4, HIGH: 0.3}
SWING, WIN = 0.6, 10               # share of last year's swing used; half window (days)
MVAR, DEAD = 0.35, 0.3              # MVar per MW; response left when the meter mostly reads exactly 0
FLAT, FDAYS = 0.4, 3               # low useless load: share, days
_FIT = {}                          # results of the current past only


def _memo(past, what, f):
    if _FIT.get('key') != past['key']:
        _FIT.clear()
        _FIT['key'] = past['key']
    if what not in _FIT:
        _FIT[what] = f()
    return _FIT[what]


def _first(past, name):
    t = past['first']
    return t[name] if isinstance(t, dict) else t


def _daily(past, name):            # daily means; a stuck meter is no information
    v = np.asarray(past['series'][name], float)
    D = v[:len(v) // 24 * 24].reshape(-1, 24)
    y = D.mean(1)
    y[np.ptp(D, 1) == 0] = np.nan
    return y


def _x(t0, days):                  # yearly curve: 5 columns
    w = 2 * np.pi * (t0.timetuple().tm_yday - 1 + t0.hour / 24 + days) / YEAR
    return np.stack([np.ones_like(w), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1)


def _normal(past, name):           # robust yearly curve of the daily mean, or None if less than a year is known
    def fit():
        y = _daily(past, name)
        if len(y) < 330:
            return None
        X = _x(_first(past, name), np.arange(len(y)) + 0.5)
        ok = good = np.isfinite(y)
        for _ in range(6):
            b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            r = np.abs(y - X @ b)
            ok = good & (r < 2.5 * 1.48 * np.median(r[ok]))
        return b
    return _memo(past, name, fit)


def _hol(name, day):               # log effect of a holiday, from base's calendar
    return base.CARD[name]['days'].get(day, (0, 0.0))[1]


def _swing(past, start, H):        # middle useful load on the same dates last year, holidays taken out; None if not known
    t0 = _first(past, MID)

    def smooth():
        y = _daily(past, MID)
        y = y * np.exp([-_hol(MID, (t0 + dt.timedelta(i)).date()) for i in range(len(y))])
        w = [y[max(0, i - WIN):i + WIN + 1] for i in range(len(y))]
        return np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in w])
    s = _memo(past, 'swing', smooth)
    x = ((start - t0).total_seconds() / 3600 + np.arange(H)) / 24 - 365
    if x[0] < 0 or x[-1] > len(s):
        return None
    r = np.interp(x, np.arange(len(s)) + 0.5, s)
    return r if np.isfinite(r).all() else None


def _day(v):                       # mean over each block of 24 steps
    k = np.arange(len(v)) // 24
    return (np.bincount(k, v) / np.bincount(k))[k]


def _season(q, y, H, start, name, past):
    if name == LOWV:
        return q + FLAT * (y[-24 * FDAYS:].mean() - _day(q.mean(0)))
    if name not in (MID, HIGH) + VAR:
        return q
    s = _swing(past, start, H)
    if s is None:
        return q
    if name in VAR:
        return q + SWING * MVAR * (DEAD if np.mean(y == 0) > 0.5 else 1.0) * (s - s[0])
    return q * (1 + SWING * (s / s[0] - 1))


def _pull(q, y, H, start, name, past):
    if name not in PULL:
        return q
    b = _normal(past, OIL if name == OIL else MID)
    if b is None:
        return q
    t = (np.arange(H) + 0.5) / 24
    C = _x(start, t) @ b
    if name == OIL:
        n = len(y) // 24 * 24
        C = C + KEEP * (y[-n:].mean() - (_x(start, (np.arange(-n, 0) + 0.5) / 24) @ b).mean())
    else:
        C = C * np.exp([_hol(name, (start + dt.timedelta(hours=i)).date()) for i in range(H)])   # keep the holiday dip
        if name == HIGH:
            C = C + np.nanmedian((_daily(past, HIGH) - _daily(past, MID))[-7:])
    return q - PULL[name] * _day(q.mean(0) - C) * (1 - np.exp(-t / TAU))


def predict(y, H, m, freq, start, name, past=None):
    q = base.base(y, H, m, freq, start, name)
    y = np.asarray(y, float)
    if past is None or np.ptp(y[-24:]) == 0 and name != LOWV:     # meter stuck
        return q
    for f in (_season, _pull):
        try:
            r = np.sort(f(q, y, H, start, name, past), 0)
            if r.shape == (9, H) and np.isfinite(r).all():
                q = r
        except Exception:
            pass
    return q
