"""Bay Area freeway occupancy. base, corrected three times:
1. The index is standard time all year, the road is on daylight saving time: 8192 hours of history are put on the clock of the road.
2. The result is mixed with a weekly profile: the sensor's own long history, moved by the last 30 days.
3. A holiday lies between the sensor's weekday and its Sunday. Where, hour by hour, is read off the same holiday in `past`, all sensors
   together; how strongly this sensor reacts, off its own past holidays. A holiday that `past` has not seen is left to base."""
import datetime as dt, functools
from zoneinfo import ZoneInfo
import numpy as np
import base

MIX = .6        # weight of the profile on ordinary days
LEAD = 40       # hours in which that weight comes in
HOL = .4        # weight of the profile on holidays
MED = .6        # centre = MED*median + (1-MED)*mean
WEEKS = 40      # weeks of `past` behind the long profile
OLD = .7        # distance from the last 30 days (in spreads) at which it counts half
TAU = 14        # days: memory of the shift
LONG = 8192     # hours of history given to base
MEM = {}


@functools.lru_cache(16)
def _changes(year):
    """clock changes of a year: (first index time, hours the road is ahead of the index)"""
    Z = ZoneInfo('America/Los_Angeles'); t = dt.datetime(year, 1, 1); p = 0; o = []
    for h in range(366*24):
        u = t+dt.timedelta(hours=h); c = int((u+dt.timedelta(hours=8)).replace(tzinfo=dt.timezone.utc).astimezone(Z).utcoffset().total_seconds()//3600)+8
        if c != p: o.append((u, c)); p = c
    return o


def _ahead(start, a, b):
    s = np.zeros(b-a, int)
    for y in range(start.year-1, start.year+2):
        for t, c in _changes(y):
            i = int((t-start).total_seconds()//3600)-a
            if i < b-a: s[max(i, 0):] = c
    return s


def _road(y, H, start):
    """history, start and steps of the horizon on the road clock"""
    n = len(y); s = _ahead(start, -n, H); r = int(s[n]); first = start+dt.timedelta(hours=r)
    if s.min() == s.max(): return y, first, np.arange(H)
    w = np.arange(-n, H)+s-r; x = np.zeros(n); c = np.zeros(n); j = w[:n]+n; ok = (j >= 0) & (j < n)
    np.maximum.at(x, j[ok], y[ok]); np.add.at(c, j[ok], 1); g = c > 0
    for i in np.flatnonzero(~g): x[i] = x[i+168] if i < 168 else x[i-168]
    return x, first, np.clip(w[n:], 0, H-1)


@functools.lru_cache(4096)
def _tag(d):
    """name of a day that is not an ordinary one"""
    m, k, w, D = d.month, d.day, d.weekday(), dt.timedelta
    for t, a, b in (('july4', 7, 4), ('xmas', 12, 25), ('newyear', 1, 1)):
        for o in (0, 1 if w == 0 else -1 if w == 4 else 0):         # Sunday -> Monday, Saturday -> Friday
            e = d-D(o)
            if (e.month, e.day) == (a, b): return 'observed' if o else t
    if w == 0:
        for t, a, lo in (('mlk', 1, 15), ('presidents', 2, 15), ('memorial', 5, 25), ('labor', 9, 1), ('columbus', 10, 8)):
            if m == a and lo <= k < lo+7: return t
    if (m, k) == (11, 11): return 'veterans'
    for i, t in enumerate(('thanks-1', 'thanks', 'thanks+1')):
        e = d-D(i-1)
        if e.month == 11 and e.weekday() == 3 and 22 <= e.day < 29: return t
    if m == 12 and k in (24, 31): return 'eve'
    if m == 12 and k > 20: return 'before' if k < 24 else 'between'
    if m == 1 and k < 4: return 'between'


def _cen(v, w=None):
    """between mean and median along the first axis, with weights"""
    if w is None: return MED*np.median(v, 0)+(1-MED)*v.mean(0)
    o = np.argsort(v); c = np.cumsum(w[o]); return MED*v[o][np.searchsorted(c, c[-1]/2)]+(1-MED)*(w@v)/c[-1]


def _full(y, start, past, name):
    """y with the older history in front"""
    s, f = past['series'][name], past['first'][name]; i = round((start-f).total_seconds()/3600)-len(y); k = min(200, len(s)-i)
    if i <= 0 or k <= 0 or np.abs(s[i:i+k]-y[:k]).max() > 1e-4: return y
    return np.concatenate([s[max(0, i-LONG):i].astype(float), y])


def _past(past):
    """sensors on the road clock (days x 24 x sensors), weekday, ordinary?, place of each holiday, reaction of each sensor"""
    if past['key'] in MEM: return MEM[past['key']]
    S, F = past['series'], past['first']; nm = list(S); f = F[nm[0]] if isinstance(F, dict) else F; n = min(len(S[k]) for k in nm); X = np.stack([S[k][:n] for k in nm], 1)
    s = _ahead(f, 0, n); w = np.arange(n)+s+f.hour; N = (w[-1]+1)//24; Z = np.full((N*24, len(nm)), np.nan, 'float32'); j = np.minimum(w, N*24-1); Z[j[::-1]] = X[::-1]
    for i in np.flatnonzero(np.isnan(Z[:, 0])): Z[i] = Z[i+168] if i < 168 else Z[i-168]
    Z = Z.reshape(N, 24, -1); day = [f.date()+dt.timedelta(i) for i in range(N)]; wd = np.array([d.weekday() for d in day]); T = [_tag(d) for d in day]; ok = np.array([t is None for t in T]); A = {}; E = []
    def near(t, w):
        i = np.flatnonzero((wd == w) & ok); return _cen(Z[np.sort(i[np.argsort(np.abs(i-t))[:8]])])
    for t in range(N):
        if T[t] and wd[t] < 5:
            p = near(t, wd[t]); x = near(t, 6)-p; a = A.setdefault(T[t], np.zeros((2, 24))); e = Z[t]-p; a += [(e*x).sum(1), (x*x).sum(1)]; E.append((T[t], e, x))
    G = {t: a[0]/a[1] for t, a in A.items()}; u = v = 0
    for t, e, x in E: x = x*G[t][:, None]; u = u+(e*x).sum(0); v = v+(x*x).sum(0)
    c = .1*np.mean(v); K = np.clip((u+c)/(v+c), 0, 1.5) if E else np.ones(len(nm))
    if len(MEM) > 1: MEM.clear()
    MEM[past['key']] = r = ({k: i for i, k in enumerate(nm)}, Z, wd, ok, G, {}, K); return r


def _long(past, name):
    """the sensor's usual week, 7 x 24"""
    ix, Z, wd, ok, G, C, K = _past(past)
    if name not in C:
        z = Z[:, :, ix[name]].astype(float); C[name] = np.stack([_cen(z[(wd == w) & ok][-WEEKS:]) for w in range(7)])
    return C[name], G, K[ix[name]]


def _blend(y, w, h, ok, L, a):
    """the week L moved to the history: shift by hour (workdays, weekend), then the rest per hour of the week, shrunk"""
    r = y-L[w, h]; P = L.copy(); M = np.zeros((7, 24)); V = np.zeros((7, 24)); g = np.zeros((7, 24), bool)
    for ws in (range(5), (5, 6)):
        m = ok & np.isin(w, ws)
        for j in range(24):
            o = m & (h == j)
            if not o.any(): continue
            c = _cen(r[o], a[o]); c *= a[o].sum()/(a[o].sum()+(2 if L.any() else 0)); v = np.mean((r[o]-c)**2)
            for x in ws:
                P[x, j] += c; u = o & (w == x)
                if u.any(): M[x, j] = _cen(r[u]-c); V[x, j] = v/u.sum(); g[x, j] = True
    s = np.mean(M[g]**2); return P+M*max(s-np.mean(V[g]), 0)/(s+1e-12)


def _profile(y, H, first, past, name):
    """profile on the horizon, which steps are special (1: holiday known from `past`, 2: not)"""
    L, G, k = _long(past, name); n = len(y); h = first.hour+np.arange(-n, H); d = h//24; h = h % 24; w = (first.weekday()+d) % 7
    T = {i: _tag(first.date()+dt.timedelta(int(i))) for i in range(d[0], d[-1]+1)}; ok = np.array([T[i] is None for i in d[:n]]); a = np.exp((np.arange(n)-n+1)/24/TAU)
    P = _blend(y, w[:n], h[:n], ok, L, a); N = _blend(y, w[:n], h[:n], ok, 0*L, a); gap = np.sqrt(np.mean((N-L)**2))/(N.std()+1e-9); P = N+(P-N)/(1+(gap/OLD)**4)
    p = P[w[n:], h[n:]]; sp = np.zeros(H, int)
    for i in range(H):
        t = T[d[n+i]]
        if t:    # on a weekend: left to base
            sp[i] = 1 if t in G and w[n+i] < 5 else 2
            if sp[i] == 1: p[i] += k*G[t][h[n+i]]*(P[6, h[n+i]]-p[i])
    return p, sp


def predict(y, H, m, freq, start, name, past):
    y = np.asarray(y, float); q = None
    try:
        x, first, w = _road(_full(y, start, past, name), H, start); x = x[-LONG:]
        q = base.base(x, H, m, freq, first, name)[:, w]
        p, sp = _profile(x[-720:], H, first, past, name); p, sp = p[w], sp[w]
        z = q+np.choose(sp, [MIX*(1-np.exp(-(np.arange(H)+1)/LEAD)), HOL, 0])*(p-q.mean(0)); z = np.sort(np.maximum(z, 0), 0)
        if z.shape == (9, H) and np.isfinite(z).all(): return z
    except Exception: pass
    if q is not None and q.shape == (9, H) and np.isfinite(q).all(): return np.sort(np.maximum(q, 0), 0)
    return base.base(y, H, m, freq, start, name)
