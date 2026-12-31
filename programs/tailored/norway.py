"""Road traffic in Norway. Mixes base with a small model by weekday and local hour (weight 0.45). Christmas week and the open Sundays in December are treated separately.
Levels and ratios are computed from the history that arrives. Only the relative shape of the hours on holidays is written by hand. If any step fails, base is returned."""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
from scipy.special import ndtri
import base

Q = np.arange(1, 10)/10
OSLO, UTC = ZoneInfo('Europe/Oslo'), dt.timezone.utc
OPT = dict(w=.45, hl=8., mt=.7, fr=.04, ss=.02, we=.001, lv=.95, lh=4., fade=20., disp=.92, wm=.7)
D = dt.date


def own(y, H, h0, wd0, o=OPT):
    """History on the local clock -> (9,H). The daily curve of each weekday is an average in which recent days count more. Monday to Thursday borrow from each other, Friday, Saturday and Sunday look mainly at themselves. Then the level of the last days corrects it once."""
    n = len(y); i = np.arange(-n, 0)+h0; day, hr = i//24, i % 24; D0 = min(day.min(), -1)
    T = np.full((1-D0, 24), np.nan); T[day-D0, hr] = y; days = np.arange(D0, 1); wd = (wd0+days) % 7; N = len(days)
    ok = np.isfinite(T); X = np.where(ok, T, 0.); S = np.full((7, 7), o['we'])
    for a in range(5):
        for b in range(5): S[a, b] = 1. if a == b else o['fr'] if 4 in (a, b) else o['mt']
    S[5, 6] = S[6, 5] = o['ss']; S[5, 5] = S[6, 6] = 1.; rec = .5**(-days/o['hl'])

    def prof(w, skip=None):
        W = (S[w][wd]*rec)[:, None]*ok
        if skip is not None: W[skip] = 0
        s = W.sum(0); return np.where(s > 1e-9, (W*X).sum(0)/np.maximum(s, 1e-12), np.nan)
    P = np.array([prof(w) for w in range(7)]); P = np.where(np.isfinite(P), P, np.nanmean(P, 0))
    F = np.array([prof(wd[k], k) for k in range(N)]); g = ok & np.isfinite(F); E = np.where(g, X-np.nan_to_num(F), 0.); F = np.where(g, F, 0.)  # guess each day from the other days, what is left is the error
    r = .5**(-days/o['lh'])*np.where(wd < 5, 1., .5); L = np.clip((r*E.sum(1)).sum()/((r*F.sum(1)).sum()+.45*F.sum()/N+1e-9), -.3, .4)
    ti = np.arange(H)+h0; td, th = ti//24, ti % 24; tw = (wd0+td) % 7; mu = np.maximum(P[tw, th]*(1+o['lv']*L*np.exp(-td/o['fade'])), .05)
    lw = .5**(-days/28.)[:, None]*g; R = np.minimum(E**2, (1.2*F+3)**2); V = np.zeros((2, 24)); k3 = lambda z: (np.roll(z, 1)+2*z+np.roll(z, -1))/4
    for c in (0, 1):
        cw = np.where((wd >= 5) == bool(c), 1., .1)[:, None]*lw; V[c] = k3((cw*R).sum(0)/np.maximum((cw*np.maximum(F, 1)**2).sum(0), 1e-9))
    v = V[(tw >= 5).astype(int), th]*o['disp']**2; a = np.maximum(mu, .5); s = np.sqrt(np.log1p(np.minimum(v, 2.)))
    return np.sort(np.maximum(a*np.exp(ndtri(Q)[:, None]*s-o['wm']*s*s/2)+mu-a, 0), 0)


def wrapped(y, H, m, freq, start, name, l0, o=OPT, **kw):
    """the same almanac (clock change, season, holidays) around own"""
    with np.errstate(all='ignore'):
        q = base._A.forecast(lambda z, h, *_: own(z, h, l0.hour, l0.weekday(), o), y.copy(), H, m, freq, start, base.INDEX_TZ, base.CARD.get(name), **kw)
    return np.sort(np.maximum(q, 0), 0)


def outages(y):
    """Eight or more zeros in a row at hours that normally have cars: an outage that does not count. Returns the cleaned history and whether the counter is down right now"""
    n = len(y); med = np.array([np.nanmedian(y[(n-1-h) % 24::24][-21:]) if np.isfinite(y[(n-1-h) % 24::24][-21:]).any() else 0 for h in range(24)])[(n-1-np.arange(n)) % 24]
    dead = ~(y > 0); z = y.copy(); i = 0; now = False
    while i < n:
        if not dead[i]: i += 1; continue
        j = i
        while j < n and dead[j]: j += 1
        if (med[i:j] >= 4).sum() >= 8: z[i:j] = np.nan
        if j == n and (med[i:j] >= 4).sum() >= 4: now = True
        i = j
    return z, now


# ---- shape of the hours on holidays (local time, 0 to 23)
PRE = np.array([1, 1, 1, 1, 1, 1, .95, .85, .85, .97, 1.06, 1.06, 1.06, 1.06, 1.06, 1, 1, 1, 1, 1, 1, 1, 1, 1])  # 21 and 22 December: school holidays, the morning peak drops
LJA = np.array([1, 1, 1, 1, 1, .95, .85, .72, .72, .9, 1.1, 1.12, 1.12, 1.12, 1.1, 1.03, .95, 1, 1, 1, 1, 1, 1, 1])  # 12-23
EVE = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1.05, 1.15, 1.25, 1.3, 1.3, 1.25, 1.15, 1.05, .9, .65, .5, .5, .65, .85, 1.05, 1.1])  # 24 December: shopping and visits around noon, nobody on the road at five when dinner starts
SHOP_EVE = np.array([.8]*8+[1, 1, 1, .95, .85, .7, .5, .35, .25]+[.25]*7)  # 24 December in a shopping area, relative to a normal Saturday
OPEN = [D(2026, 12, 6), D(2026, 12, 13), D(2026, 12, 20)]  # on the three Sundays before Christmas shops may open from 14:00 to 20:00
SUN_OPEN = np.array([0]*12+[.12, .38, .5, .5, .5, .55, .6, .7, .8, .6, .2, 0])  # how much an open Sunday adds, relative to a normal Saturday


def spread(mid, sd):
    return np.maximum(mid, .05)*np.exp(ndtri(Q)[:, None]*np.sqrt(sd**2+1/np.maximum(mid, 1)))


def shopping(y, lt, days, hrs):
    """Shopping area: Saturday is close to a working day, and Sunday (all shops closed) has almost no cars. If so, return the daily curves of a normal Saturday and a closed Sunday and the open Sundays that have passed"""
    T = {}
    for v, d, h in zip(y, days, hrs): T.setdefault(d, np.full(24, np.nan))[h] = v
    full = {d: r for d, r in T.items() if np.isfinite(r).sum() >= 22}; last = max(T)
    pick = lambda f, k: [full[d] for d in sorted(full) if f(d)][-k:]
    sat = pick(lambda d: d.weekday() == 5, 3); sun = pick(lambda d: d.weekday() == 6 and d not in OPEN, 4); wk = pick(lambda d: d.weekday() < 4, 12)
    if len(sat) < 2 or len(sun) < 2 or len(wk) < 4: return None
    A, B, C = (np.nanmean(x, 0) for x in (sat, sun, wk))
    if not (np.nansum(A) > .7*np.nansum(C) and np.nansum(B) < .35*np.nansum(A)): return None
    return np.nan_to_num(A), np.nan_to_num(B), [full[d] for d in OPEN if d in full]


def holidays(q, y, H, m, freq, start, name, l0, z):
    lt = [(start+dt.timedelta(hours=k)).replace(tzinfo=UTC).astimezone(OSLO) for k in range(H)]; fd = np.array([t.date() for t in lt]); fh = np.array([t.hour for t in lt])
    if fd[-1] < OPEN[0]: return q
    n = len(y); h = [(start+dt.timedelta(hours=k-n)).replace(tzinfo=UTC).astimezone(OSLO) for k in range(n)]; q = q.copy()
    shop = shopping(z, None, [t.date() for t in h], [t.hour for t in h])
    if fd[-1] >= D(2026, 12, 21) and shop is None:
        for d, c in ((D(2026, 12, 21), PRE), (D(2026, 12, 22), PRE), (D(2026, 12, 23), LJA)): k = fd == d; q[:, k] *= c[fh[k]]
    if fd[-1] >= D(2026, 12, 24) and shop is None:
        x = wrapped(z, H, m, freq, start, name, l0, gain=0.)  # small changes in early December must not alter the strength of the holidays in the almanac
        for d in (D(2026, 12, 24), D(2026, 12, 25), D(2026, 12, 26)):
            k = fd == d; e = x[:, k]*(EVE[fh[k]] if d.day == 24 else 1.); q[:, k] = np.maximum(e[4]+(e-e[4])*1.2, 0)
    if shop is not None:
        A, B, past = shop
        for d in OPEN:
            k = fd == d
            if not k.any(): continue
            c = B+A*SUN_OPEN; sd = .33
            if past: c = np.nan_to_num(np.nanmean(past, 0))*1.05*.85+c*.15; sd = .2
            q[:, k] = spread(c, np.where(np.arange(24) < 12, .3, sd))[:, fh[k]]
        for d, c in ((D(2026, 12, 24), np.maximum(A*SHOP_EVE, .6*B)), (D(2026, 12, 25), .65*B), (D(2026, 12, 26), .95*B), (D(2026, 12, 27), 1.1*B)):
            k = fd == d
            if k.any(): q[:, k] = spread(c, .35)[:, fh[k]]
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); z, dead = outages(y)
        if dead or np.isfinite(z).sum() < 9*24: return b
        l0 = start.replace(tzinfo=UTC).astimezone(OSLO); q = (1-OPT['w'])*b+OPT['w']*wrapped(z, H, m, freq, start, name, l0)
        if not np.isfinite(q).all(): return b
        try:
            x = holidays(q, y, H, m, freq, start, name, l0, z)
            if x.shape == q.shape and np.isfinite(x).all(): q = x
        except Exception: pass
        return np.sort(np.maximum(q, 0), 0)
    except Exception:
        return b
