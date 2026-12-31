"""Hourly household load in Sceaux, indexed by local clock time."""
import datetime as dt

import numpy as np

import base


def _saturday(year, month, day):
    d = dt.date(year, month, day)
    return d + dt.timedelta(days=(5 - d.weekday()) % 7)


def _school_break(d):
    # Approximate Paris school weeks for this period. Spring follows
    # the February break by eight weeks. Start after the first Saturday.
    year = d.year
    feb = (d - _saturday(year, 2, 14)).days
    autumn = (d - _saturday(year, 10, 22)).days
    return (1 <= feb <= 15 or 1 <= feb - 8 * 7 <= 15 or
            1 <= autumn <= 10 or d > _saturday(year, 12, 18) or
            d <= dt.date(year, 1, 3))


def _day_type(d):
    if (d.month, d.day) in {(1, 1), (5, 1), (5, 8), (7, 14), (8, 15),
                            (11, 1), (11, 11), (12, 25)}:
        return 6
    # Easter Monday, Ascension and Whit Monday
    easter = {2008: (3, 23), 2009: (4, 12), 2010: (4, 4)}.get(d.year)
    if easter and (d - dt.date(d.year, *easter)).days in (1, 39, 50):
        return 6
    return d.weekday()


def _calendar(start, n, H):
    hours = start.hour + np.arange(-n, H)
    first, last = int(hours[0] // 24), int(hours[-1] // 24)
    dates = [start.date() + dt.timedelta(days=i) for i in range(first, last + 1)]
    j = hours // 24 - first
    w = np.array([_day_type(d) for d in dates])[j]
    t = np.array([d.timetuple().tm_yday for d in dates])[j]
    school = np.array([_school_break(d) for d in dates])[j]
    angle = 2 * np.pi / 365
    winter = np.cos((t - 10) * angle)
    cold = np.clip(2 * winter - .75, 0, 1)
    warm = np.clip(-2 * np.cos(t * angle) - 1, 0, 1)

    # Ramp into the summer break in early July and out by September.
    summer = np.interp(t, [182, 196, 227, 245], [0, 1, 1, 0])
    vacation = np.maximum(summer, .75 * school)
    scale = (1 + .25 * winter) * (1 - .5 * summer) * (1 - .25 * vacation * school)
    return hours % 24, w, cold, warm, vacation, scale


def _routine(h, w, cold, warm, vacation):
    # Relative activity above idle. The two usual peaks define unit height.
    r = np.interp(h, [0,  2,   6,   7,  8, 9,  12,  16, 18, 19, 21, 22, 24],
                     [.2, .05, .05, .4, 1, .7, .55, .1, .1, .2, 1,  1,  .2])
    extra = .2
    afternoon = np.clip((h - 12) / 4, 0, 1) * (h < 21)
    r += cold * (extra * afternoon - .1 * r)
    r -= .1 * cold * ((h >= 22) & (w < 5))

    # More activity on Wednesday afternoons and early on Friday evenings.
    wed, fri, sat, sun = w == 2, w == 4, w == 5, w == 6
    r += extra * (wed & (h >= 12) & (h <= 18))
    r += extra * (cold * (wed | fri) + fri) * ((h == 18) | (h == 19))

    # Late Saturday night spills into Sunday, followed by a slow morning.
    r = np.where(sat & (h < 9), r * np.clip(.5 + .25 * (h - 7), .5, 1), r)
    r = np.where(sun & (h < 12), np.maximum(.7 ** (h + 1), .1 * (h - 6)), r)
    r = np.where((sat | sun) & (h >= 12) & (h <= 20), np.maximum(.6, r + extra), r)
    r += extra * (sat + cold * sun) * ((h >= 18) & (h <= 20))
    r += extra * cold * ((w >= 5) & (h == 19))

    # Weaker peaks on long days. Breaks also flatten the normal routine.
    r *= 1 - .25 * warm * ((h == 8) | (h == 21) | ((w >= 5) & (h >= 12)))
    r -= extra * warm * ((h == 21) | ((w >= 5) & (h >= 16) & (h <= 18)))
    return r + .5 * vacation * (.25 - r)


def _adjust(y, q, start):
    n, H = len(y), q.shape[1]
    h, w, cold, warm, vacation, scale = _calendar(start, n, H)
    activity = scale * _routine(h, w, cold, warm, vacation)
    low, high = np.quantile(y, [.1, .9])
    if high <= low:
        return q
    # Estimate amplitude both from peak width and from total consumption.
    span = (high - low) / scale[:n].mean()
    energy = (y.mean() - low) / activity[:n].mean()
    load = low + .5 * (span + energy) * activity[n:]

    center = q.mean(axis=0)
    # Keep the short-term response, then correct the daily shape and
    # pull towards the median where sporadic spikes skew the mean.
    ramp = np.minimum(np.arange(H) / 3, 1)
    point = center + ramp * (.8 * (load - center) + .6 * (q[4] - center))
    point = np.maximum(point, y.min())
    positive = np.maximum(q, 0)
    avg = positive.mean(axis=0)
    factor = np.divide(point, avg, out=np.ones(H), where=avg > 0)
    return np.where(avg > 0, positive * factor, point)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        out = _adjust(np.asarray(y, float), q, start)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q
