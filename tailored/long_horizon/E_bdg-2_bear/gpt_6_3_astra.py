import datetime as dt
from functools import lru_cache

import numpy as np
import base


@lru_cache(None)
def calendar(d):
    """Local civil dates. Approximate term boundaries with weekday rules."""
    w = d.weekday()
    md = d.month * 100 + d.day
    thanksgiving = d.month == 11 and 22 <= d.day + 3 - w <= 28
    closed = (
        md == 101 or md == 102 and w == 0
        or w == 0 and (115 <= md <= 121 or 215 <= md <= 221
                       or 525 <= md <= 531 or 901 <= md <= 907)
        or w == 4 and 325 <= md <= 331 or md == 704
        or md == 1111 or md == 1110 and w == 4
        or thanksgiving and w in (3, 4) or md >= 1224
    )

    def since(month, day, weekday):
        # Days since the specified weekday on or before this date
        z = dt.date(d.year, month, day)
        return (d - z).days + (z.weekday() - weekday) % 7

    jan = since(1, 21, 0)
    march = since(3, 31, 4)
    may = since(5, 14, 5)
    aug = since(8, 26, 2)
    dec = since(12, 17, 5)
    summer = since(6, 21, 0) >= 0 and since(8, 14, 5) < 0
    vacation = jan <= 0 or may >= 0 > aug or dec >= 0 or -4 <= march <= 0
    exams = -12 <= may < 0 or -12 <= dec < 0
    finals = -5 <= may < 0 or -5 <= dec < 0
    away = jan <= -3 or may >= 0 and aug < -4 or dec >= 0
    short = -6 <= march <= 1 or thanksgiving and w >= 2
    return (w, closed, vacation, summer, exams, finals, away, short,
            thanksgiving and w == 2, aug)


def classroom(y, h, w, status, age):
    # Sparse timetable. Start at a multiple of the local idle load, then
    # pool matching hours by session, MWF vs TuTh, and exact weekday.
    shape = np.select([(h >= 8) & (h < 16), (h >= 16) & (h < 18),
                       (h == 7) | ((h >= 18) & (h < 21))], [1., .6, .15])
    amp = np.select([status == k for k in (1, 2, 3, 4)], [5., 3., 2., .5])
    f = np.percentile(y, 15) * (1 + amp * shape)
    for group, prior in [(status, 4), (2 * status + w % 2, 2), (7 * status + w, 1)]:
        code = 24 * group + h
        idx = code[:len(y)]
        size = code.max() + 1
        total = np.bincount(idx, age * y, minlength=size)
        count = np.bincount(idx, age, minlength=size)
        f = (total[code] + prior * f) / (count[code] + prior)
    return f[len(y):]


def model(y, H, start, name):
    i = int(name[-3:])
    n = len(y)
    t = np.arange(-n, H) + start.hour
    h = t % 24
    days = range(t[0] // 24, t[-1] // 24 + 1)
    table = np.array([calendar(start.date() + dt.timedelta(days=d)) for d in days])
    fields = table[t // 24 - days.start].T
    w, aug = fields[0], fields[-1]
    off, vac, summer, exams, finals, away, short, wed = fields[1:-1].astype(bool)
    weekend = w >= 5
    age = np.exp(np.arange(-n, 0) / (24 * 12))
    if i == 9:
        status = np.select([weekend | off | wed, summer & (w < 4), vac, finals, exams],
                           [0, 2, 0, 4, 3], 1)
        return classroom(y, h, w, status, np.sqrt(age))

    # Normalize both sides of a term boundary to the same occupancy.
    mult = np.ones(len(t))
    if i == 10:
        mult = np.where(away, np.where((h < 2) | (h >= 19), .5, .6),
                        np.where(short, .7, 1.))
    if i in (0, 13, 18):
        strength = (vac | wed) + .25 * exams
        if i == 18:
            strength += np.where(aug >= 0, np.maximum(0, 1 - aug / 14), 0)
            mult -= .16 * strength
        else:
            day = (h >= 9) & (h < 18) & ~weekend
            mult -= (.3 if i == 0 else .22) * np.where(day, 1., .4) * strength
    x = y / mult[:n]
    group = 24 * weekend + h
    dow = 24 * w + h

    def avg(code, v, weight):
        idx = code[:n]
        size = code.max() + 1
        total = np.bincount(idx, weight * v, minlength=size)
        count = np.bincount(idx, weight, minlength=size)
        return total / np.maximum(count, 1e-9)

    # Clip deviations within comparable slots before borrowing across days.
    wt = age * ~off[:n]
    center = avg(group, x, wt)[group[:n]]
    dev = avg(group, abs(x - center), wt)[group[:n]]
    cap = 2 * dev + .04 * x.std()
    clean = np.clip(x, center - cap, center + cap)
    pooled = avg(group, clean, wt)
    exact = avg(dow, clean, np.sqrt(wt))
    same = .25
    if i in (0, 13, 17, 18, 19, 21):
        same = np.where(w >= 4, .6, .35)
    if i in (2, 3, 6, 7, 8, 15, 16):
        same = .1
    f = (1 - same) * pooled[group] + same * exact[dow]
    work = .55 if i in (4, 20) else .25 if i in (1, 2, 6, 7, 8, 11, 12, 15, 16) else 0.
    f = np.where(off, (1 - work) * pooled[24 + h] + work * f, f)

    # Separate the last reading, yesterday's variation and slower shifts.
    r = x - f[:n]
    b = np.arange(H)
    level = r[-24:].mean()
    decay = 36
    if i in (2, 3, 6, 7, 8, 11, 15, 16, 19, 20):
        smooth = np.convolve(np.pad(r[-24:], 2, 'edge'), np.ones(5) / 5, 'valid')
        level = smooth[b % 24]
        if i not in (16, 20):
            level = (level + r[-6:].mean()) / 2
        decay = 48
    slow = 0
    if i in (2, 3, 8, 11, 17, 18, 19):
        slow = r[-72:].mean() * (.75 if i in (2, 8) else .4)
    if i == 16:
        slow = np.median(r[h[:n] < 6][-18:])
    shift = slow + (level - slow) * np.exp(-b / decay)
    shift += (r[-1] - np.ravel(level)[0]) * np.exp(-(b + 1) / 4)
    return (f[n:] + shift) * mult[n:]


def blend(i, H):
    if i == 9:
        return .9
    weight = .5 if i in (2, 3, 6, 7, 8, 10, 11, 15, 16, 19) else .8
    if i == 8:
        weight = .2
    return weight * (1 - .6 * np.exp(-np.arange(H) / 4))


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        p = model(np.asarray(y, float), H, start, name)
        center = b.mean(0)
        target = np.maximum(0, center + blend(int(name[-3:]), H) * (p - center))
        # Recenter the quantiles, contracting only to prevent negative loads.
        width = np.minimum(1, target / np.maximum(center - b[0], 1e-12))
        q = np.maximum(0, target + width * (b - center))
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return b
