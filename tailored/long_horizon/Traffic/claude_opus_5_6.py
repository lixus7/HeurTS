"""Bay Area freeway occupancy. Two corrections around base:
1. The index is standard time all year, but the road lives on daylight saving time: after a clock change the daily curve
   moves by one hour in the index. History and horizon are put on the clock of the road before base sees them.
2. The result is mixed with a plain weekly profile of the last 30 days: holidays left out, Monday to Thursday shrunk together.
   A sensor whose last week has left its own profile (new regime, repair, road works) gets less of it."""
import datetime as dt, functools
from zoneinfo import ZoneInfo
import numpy as np
import base

MIX = .5        # largest weight of the weekly profile on ordinary days
TOL = .3        # drift of the last week (share of the profile's own spread) at which that weight is halved
MED = .75       # profile = MED*median + (1-MED)*mean of the same hour of the week
POOL = .6       # how far Monday..Thursday go towards their common mean
PST = 8         # the index runs 8 hours behind UTC all year


@functools.lru_cache(16)
def _changes(year):
    """clock changes of a year in index time: (first step on the new clock, hours the road is ahead of the index)"""
    Z = ZoneInfo('America/Los_Angeles'); t = dt.datetime(year, 1, 1); p = 0; o = []
    for h in range(366*24):
        u = t+dt.timedelta(hours=h); c = int((u+dt.timedelta(hours=PST)).replace(tzinfo=dt.timezone.utc).astimezone(Z).utcoffset().total_seconds()//3600)+PST
        if c != p: o.append((u, c)); p = c
    return o


def _ahead(start, a, b):
    """hours that the road clock is ahead of the index, steps a..b-1"""
    s = np.zeros(b-a, int)
    for y in range(start.year-1, start.year+2):
        for t, c in _changes(y):
            i = int((t-start).total_seconds()//3600)-a
            if i < b-a: s[max(i, 0):] = c
    return s


def _road(y, H, start):
    """history on the road clock, start on the road clock, where each step of the horizon lies on it"""
    n = len(y); s = _ahead(start, -n, H); r = int(s[n]); first = start+dt.timedelta(hours=r)
    if s.min() == s.max(): return y, first, np.arange(H), False
    w = np.arange(-n, H)+s-r; x = np.zeros(n); c = np.zeros(n); j = w[:n]+n; ok = (j >= 0) & (j < n)
    np.maximum.at(x, j[ok], y[ok]); np.add.at(c, j[ok], 1); g = c > 0
    for i in np.flatnonzero(~g): x[i] = x[i+168] if i < 168 else x[i-168]        # the hour that was jumped over: same hour a week away
    return x, first, np.clip(w[n:], 0, H-1), True


def _special(name):
    """holidays and other clearly quiet days in base's own calendar"""
    c = base.CARD.get(name); return {d for d, (p, l) in c['days'].items() if np.sum(p) > .3 or l < -.04} if c else set()


def _profile(y, H, first, off):
    """weekly profile on the horizon, which steps are special days, and how far the last week has drifted from the profile"""
    n = len(y); h = first.hour+np.arange(-n, H); d = h//24; k = ((first.weekday()+d) % 7)*24+h % 24
    u = np.arange(d[0], d[-1]+1); sp = np.array([first.date()+dt.timedelta(int(i)) in off for i in u])[d-d[0]]; P = np.zeros(168)
    for i in range(168):
        a = k[:n] == i; v = y[a & ~sp[:n]]; v = v if len(v) else y[a]; P[i] = MED*np.median(v)+(1-MED)*v.mean()
    P = P.reshape(7, 24); P[:4] += POOL*(P[:4].mean(0)-P[:4]); P = P.ravel()
    e = y-P[k[:n]]; a = (np.arange(n) >= n-168) & (k[:n] < 120) & ~sp[:n]; g = [e[a & (h[:n] % 24 == i)] for i in range(24)]   # working days of the last week
    return P[k[n:]], sp[n:], np.sqrt(np.mean([v.mean()**2 if len(v) else 0. for v in g]))/(P.std()+1e-9)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        x, first, w, moved = _road(y, H, start)
        q = base.base(x, H, m, freq, first, name)[:, w] if moved else base.base(y, H, m, freq, start, name)
        p, sp, drift = _profile(x, H, first, _special(name)); p, sp = p[w], sp[w]
        q = q+np.where(sp, 0, MIX/(1+(drift/TOL)**2))*(p-q.mean(0)); q = np.sort(np.maximum(q, 0), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
