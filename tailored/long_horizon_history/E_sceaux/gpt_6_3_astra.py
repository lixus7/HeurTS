"""Sceaux household demand, in local clock time."""
import datetime as dt

import numpy as np
import base


_CACHE = {}
_DAY = 24
_TAIL = .1
_FIXED = {"01-01", "05-01", "05-08", "07-14", "08-15", "11-01", "11-11", "12-25"}
# Easter Monday, Ascension and Whit Monday in the covered period.
_MOVABLE = {"2009-04-13", "2009-05-21", "2009-06-01",
            "2010-04-05", "2010-05-13", "2010-05-24"}


def _day(d):
    def saturday(month, day):
        a = dt.date(d.year, month, day)
        return a + dt.timedelta(days=(5 - a.weekday()) % 7)

    iso = d.isoformat()
    w = 6 if iso[5:] in _FIXED or iso in _MOVABLE else d.weekday()
    # Approximate Paris school breaks, starting after Saturday.
    feb = (d - saturday(2, 14)).days - 1
    autumn = (d - saturday(10, 22)).days
    school = (0 <= feb <= 14 or 0 <= feb - 8*7 <= 14 or 1 <= autumn <= 10
              or d > saturday(12, 18) or d <= dt.date(d.year, 1, 3))
    summer = max(0, min(1, (d - dt.date(d.year, 7, 1)).days / 14,
                        (dt.date(d.year, 9, 2) - d).days / 18))
    return w, d.timetuple().tm_yday, school, summer


def _calendar(start, n, H):
    hours = start.hour + np.arange(-n, H)
    days = hours // _DAY
    first = int(days[0])
    dates = [_day(start.date() + dt.timedelta(days=i))
             for i in range(first, int(days[-1]) + 1)]
    w, t, school, summer = np.array(dates).T[:, days - first]
    angle = 2 * np.pi / 365
    winter = np.cos((t - 10) * angle)
    cold = np.clip(2 * winter - .75, 0, 1)
    warm = np.clip(-2 * np.cos(t * angle) - 1, 0, 1)
    scale = (1 + .25 * winter) * (1 - .5 * summer) * (1 - .1 * school)
    vacation = np.maximum(summer, .75 * school)
    delay = np.where(summer == 1, 1, school * np.clip(np.cos((t+10)*angle), 0, .5))
    return hours % _DAY, w.astype(int), cold, warm, vacation, scale, delay


def _routine(clock, h, w, cold, warm, vacation):
    r = clock[h]
    wed, fri, sat, sun = w == 2, w == 4, w == 5, w == 6
    # Winter shifts consumption towards the afternoon and early evening.
    ramp = np.clip((h - 11) / 4, 0, 1) * (h < 21)
    r += cold * (.25 * ramp - .1 * r)
    r -= .1 * cold * ((h > 21) & (w < 5))
    r += .125 * (wed & (h >= 12) & (h < 20))
    r += .2 * (fri + cold * (wed | fri)) * ((h == 18) | (h == 19))

    # A later start on Saturdays. Saturday evening extends into Sunday.
    r = np.where(sat & (h < 9), r * np.clip(.5 + .25*(h-7), .5, 1), r)
    r += .1 * (sat & (h >= 9) & (h < 12)) * (1 - warm)
    r = np.where(sun & (h < 12), np.maximum(.7**(h+1), .125*(h-7)), r)
    r += .1 * (cold - warm) * (sun & (h < 3))
    r = np.where((w >= 5) & (h >= 12) & (h <= 20), np.maximum(.6, r+.2), r)
    r += .2 * (sat + cold * sun) * ((h >= 18) & (h <= 20))
    r += .2 * cold * ((w >= 5) & (h == 19))
    r = np.where(sat & (h >= 21), .5 * (r + .75), r)
    r -= .1 * (sun & ((h == 12) | (h == 20)))

    r *= 1 - .25 * warm * ((h == 8) | (h == 21) | ((w >= 5) & (h >= 12)))
    r -= .2 * warm * ((h == 21) | ((w >= 5) & (h >= 16) & (h <= 18)))
    # Keep more of the ordinary clock at the edges of summer break.
    flatten = np.where(vacation == .75, .5 + .25*cold, vacation**2)
    r += .5 * flatten * (.25 - r)
    return r * (1 - .5 * warm * ((w < 5) & (h >= 12) & (h < 18)))


def _history(past, name):
    key = past['key']
    if key not in _CACHE:
        _CACHE.clear()
        y = np.asarray(past['series'][name], float)
        start = past['first'][name]
        h, w, cold, warm, vac, scale, _ = _calendar(start, 0, len(y))
        normal = vac == 0
        low, high = np.quantile(y[normal], [_TAIL, 1 - _TAIL])
        span = (high - low) / scale[normal].mean()
        if not span > 0:
            raise ValueError("No usable range")
        z = (y - low) / (span * scale)
        mild = normal & (w < 5) & (cold == 0) & (warm == 0)
        clock = np.empty(_DAY)
        for i in range(_DAY):
            a = z[mild & (h == i)]
            if not len(a):
                raise ValueError("No mild weekday reference")
            clock[i] = .5 * (a.mean() + np.median(a))

        # Limit isolated appliance spikes and shrink sparse weekday slots.
        residual = z - _routine(clock, h, w, cold, warm, vac)
        slot = (_DAY*w + h)[normal]
        count = np.bincount(slot, minlength=7*_DAY)
        adj = np.bincount(slot, np.clip(residual[normal], -.5, .5), minlength=len(count))
        _CACHE[key] = clock, low, span, adj / (count + 12)
    return _CACHE[key]


def _point(y, q, start, clock, low, span, adj):
    n, H = len(y), q.shape[1]
    h, w, cold, warm, vac, scale, delay = _calendar(start, n, H)
    r = _routine(clock, h, w, cold, warm, vac)
    morning = (h >= 7) & (h < 10)
    r[2:] += delay[2:] * morning[2:] * (r[:-2] - r[2:])
    r += .5 * adj[_DAY*w+h] * (1 - vac) * (w < 5)
    activity = span * scale * r
    load = .5 * (low + np.quantile(y, _TAIL)) + activity[n:]
    center = q.mean(0)
    p = load + .2 * (center - load) + .5 * (q[4] - center)
    p = np.where((w[n:] >= 5) & (h[n:] >= 12), load, p)
    idle = np.median(y[(h[:n] >= 2) & (h[:n] < 7)])
    night = (h >= 1) & (h < 7) & ((w != 6) | (h >= 3))
    p += .5 * night[n:] * (idle - p)

    # Brief persistence of unusually low or high activity during holidays.
    lead = np.arange(H)
    window = 3 * _DAY
    expected = activity[n-window:n].mean()
    if expected > 0:
        pace = (y[-window:].mean() - idle) / expected
        p += .5 * np.clip(pace-1, -.75, .75) * vac[n:] * np.exp(-lead/window) * (p-idle)
    return center + np.minimum(lead/3, 1) * (p - center)


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        p = _point(np.asarray(y, float), q, start, *_history(past, name))
        p = np.maximum(p, np.min(y))
        positive = np.maximum(q, 0)
        avg = positive.mean(0)
        factor = np.divide(p, avg, out=np.ones(H), where=avg > 0)
        out = np.where(avg > 0, positive * factor, p)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q
