"""Almanac: put what a language model knows about a data source around any forecaster.

A page says how high the level usually is in each month, which days are special and which weekday they resemble,
whether the series follows wall clocks, the tides or the sun. `forecast` removes these effects from the history,
calls the forecaster, and puts them back. Nothing is trained, and without a page nothing changes.

    q = forecast(predict, y, H, m, freq, start, index_tz, page)

predict   any function (y, H, m, freq) -> array (9, H) of the quantiles 0.1 to 0.9
start     datetime of the first forecast step, naive, in the time zone `index_tz` of the index
page      dictionary made by `merge` from the pages of one or several writers
"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np

DAY = 86400
WD = ('Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun')
MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])      # middle of each month, day of the year
OPT = dict(clock=True, tide=True, season=1., days=1., sun=2, floor=.15, past=True, times=1., like=1., gain=.05, gmax=2., widen=.3, weeks=8)


# ---------------------------------------------------------------- merging the pages of several writers

def _curve12(months, scale):
    """twelve numbers -> deviations from their mean, as logarithms for a ratio"""
    a = np.array(months, float)
    if a.shape != (12,) or not np.isfinite(a).all(): return None
    if scale == 'ratio':
        if (a <= 0).any(): return None
        a = np.log(a)
    return a-a.mean()


def merge(groups):
    """one group per writer, all for the same series -> one page"""
    g = [x for x in groups if x]
    if not g: return None
    n = len(g); vote = lambda f: sum(bool(f(x)) for x in g)*2 > n
    scale = 'ratio' if vote(lambda x: x.get('scale') == 'ratio') else 'add'
    c = dict(scale=scale, clock='wall' if vote(lambda x: x.get('clock') == 'wall') else 'other', tide=vote(lambda x: x.get('tide')), n=n)
    tz = [x.get('tz') for x in g if x.get('tz')]; c['tz'] = max(set(tz), key=tz.count) if tz else None
    s = [x['sun'] for x in g if isinstance(x.get('sun'), dict)]
    c['sun'] = (float(np.median([v['lat'] for v in s])), float(np.median([v['lon'] for v in s]))) if 2*len(s) > n else None
    M = []
    for x in g:
        v = _curve12(x['months'], scale) if x.get('months') and x.get('scale') == scale else None
        M.append(np.zeros(12) if v is None else v*float(np.clip(x.get('sure_months', 1) if x.get('sure_months') is not None else 1, 0, 1)))
    c['months'] = np.mean(M, 0); D = {}
    for x in g:
        w = float(np.clip(x.get('sure_days', 1) if x.get('sure_days') is not None else 1, 0, 1)); seen = {}
        for e in x.get('days') or []:
            try: d = dt.date.fromisoformat(str(e['date'])[:10]); t = float(e.get('times', 1) or 1)
            except Exception: continue
            seen[d] = (str(e.get('like', 'same'))[:3].title(), t if t > 0 else 1.)
        for d, (k, t) in seen.items():
            p, l = D.setdefault(d, (np.zeros(7), [])); l.append(w*np.log(np.clip(t, .02, 50)))
            if k in WD: p[WD.index(k)] += w/n
    c['days'] = {d: (p, float(np.sum(l))/n) for d, (p, l) in D.items()}                       # share of votes for each weekday, mean log factor
    return c


# ---------------------------------------------------------------- the pieces

def _sec(freq):
    f = str(freq).upper().split('-')[0]; u = f.lstrip('0123456789'); k = int(f[:len(f)-len(u)] or 1)
    s = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600, 'D': DAY}.get(u); return s*k if s else None


def _offsets(start, sec, a, b, itz, tz):
    """seconds that the wall clock of tz runs ahead of the index, for the steps a..b-1"""
    Z, I = ZoneInfo(tz), ZoneInfo(itz); o = np.zeros(b-a); q = np.arange(a, b)*sec; h = q//3600; u = np.unique(h)
    f = np.array([(lambda t: (t.astimezone(Z).utcoffset()-t.utcoffset()).total_seconds())((start+dt.timedelta(hours=int(x))).replace(tzinfo=I)) for x in u]) if (b-a)*sec < 40*DAY*30 else np.zeros(len(u))
    return f[np.searchsorted(u, h)]


def _season(c12, day):
    """smooth yearly curve through the twelve monthly values: three harmonics fitted to them"""
    w = 2*np.pi/365.25; X = lambda d: np.stack([np.ones_like(d)]+[f(k*w*d) for k in (1, 2, 3) for f in (np.cos, np.sin)], -1)
    return X(np.asarray(day, float))@np.linalg.lstsq(X(MID), c12, rcond=None)[0]


def _doy(start, sec, idx):
    return (start-dt.datetime(start.year, 1, 1)).total_seconds()/DAY+np.asarray(idx)*sec/DAY


def _sunlight(start_utc, sec, idx, lat, lon):
    """height of the sun above the horizon (sine), averaged over the step"""
    o = 0
    for f in (1/6, .5, 5/6):
        t = _doy(start_utc, sec, np.asarray(idx)+f); g = 2*np.pi*(t-1)/365.25; hr = (t % 1)*24
        dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
        eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
        a = np.deg2rad(15*(hr+lon/15+eq-12)); la = np.deg2rad(lat); s = np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), 0); o = o+s**1.15/3
    return o


TIDES = dict(M2=(28.9841042, 1.), S2=(30., .46), N2=(28.4397295, .19), K2=(30.0821373, .13), K1=(15.0410686, .58), O1=(13.9430356, .41), P1=(14.9589314, .19), Q1=(13.3986609, .08), L2=(29.5284789, .03), T2=(29.9589333, .03), NU2=(28.5125831, .04), MU2=(27.9682084, .03), N22=(27.8953548, .03),
             J1=(15.5854433, .03), M1=(14.4966939, .03), OO1=(16.1391017, .02), RHO=(13.4715145, .02), S1=(15., .02), M3=(43.4761563, .02), M4=(57.9682084, .05), MS4=(58.9841042, .03), MN4=(57.4238337, .03), S4=(60., .01), M6=(86.9523127, .02), MK3=(44.0251729, .02), MF=(1.0980331, .03), MM=(.5443747, .03))


def _tide(y, sec, H, lam=.02):
    """astronomical tide of the history and the horizon: known periods, amplitudes from this history"""
    n = len(y); h = sec/3600; g = np.flatnonzero(np.isfinite(y))
    if len(g)*h < 15*24: return None
    v = list(TIDES.values()); w = np.array([x[0] for x in v])*np.pi/180*h; a = np.array([x[1] for x in v]); t = np.arange(n+H)-n; M = np.outer(t, w); X = np.c_[np.cos(M), np.sin(M)]*np.r_[a, a]
    if len(g) > 4096: g = g[::len(g)//2048]
    Z = np.c_[X[g], np.ones(len(g)), t[g]/n, (t[g]/n)**2]; x = y[g]; r = np.ones(len(g)); P = np.diag(np.r_[np.full(2*len(a), lam), 0, 0, 0])
    for _ in range(3):
        A = (Z*r[:, None]).T@Z/r.sum(); b = np.linalg.solve(A+P*np.trace(A[:2*len(a), :2*len(a)])/(2*len(a))+1e-12*np.eye(len(P)), (Z*r[:, None]).T@x/r.sum()); e = np.abs(x-Z@b); r = 1/np.maximum(e, 1.5*np.median(e)+1e-12)
    return X@b[:2*len(a)]


def _table(z, a, s, N):
    """the last N whole local days as rows; the last row is the day before the forecast day"""
    n = len(z); T = np.full((N, s), np.nan); j = np.arange(max(0, n-N*s-a), n); d = (j-n+a)//s; k = (j-n+a) % s; ok = (d < 0) & (d >= -N); T[d[ok]+N, k[ok]] = z[j[ok]]; return T


def _gap(T, wd, off, w, r, weeks):
    """by how much weekday r differs from weekday w, slot by slot, shrunk by how steady the difference is"""
    N, s = T.shape; D = []
    if r == w: return np.zeros(s)
    for c in [c for c in range(-N, 0) if wd(c) == r and c not in off][-weeks:]:
        m = [b for b in (c-(r-w) % 7, c+(w-r) % 7) if -N <= b < 0 and b not in off]
        if m: D.append(T[c+N]-np.nanmean([T[b+N] for b in m], 0))
    if len(D) < 3: return np.zeros(s)
    D = np.array(D); k = max(1, s//24)
    if s >= 12: P = np.concatenate([D[:, -k:], D, D[:, :k]], 1); D = np.nanmean([P[:, i:i+s] for i in range(2*k+1)], 0)
    g = np.nanmedian(D, 0); g = np.where(np.isfinite(g), g, 0.); v = (g*g).mean(); return g*v/(v+np.nanmean((D-g)**2)+1e-30)


# ---------------------------------------------------------------- around any forecaster

def forecast(predict, y, H, m, freq, start, index_tz, page, **opt):
    z, H2, back = prepare(y, H, m, freq, start, index_tz, page, **opt)
    q = back(np.asarray(predict(z, H2, m, freq), float)); top = np.nanmax(np.abs(np.asarray(y, float)))
    if not np.isfinite(q).all() or top > 0 and np.abs(q).max() > 100*top:                      # something went wrong: forecast without the page
        q = np.sort(np.asarray(predict(y, H, m, freq), float), 0)
    return q


def read_pages(files, names):
    """files: the JSON pages of several writers. names: {source: list of series}. Returns {source: {series: page}}"""
    import json
    W = []
    for f in files:
        J = json.load(open(f, encoding='utf-8')); J = J.get('sources', J); o = {}
        for n, K in names.items():
            for g in J.get(n) or []:
                for k in (K if g.get('series') in ('all', ['all']) else g.get('series') or []): o[n, k] = g
        W.append(o)
    return {n: {k: merge([o.get((n, k)) for o in W]) for k in K} for n, K in names.items()}


def prepare(y, H, m, freq, start, index_tz='UTC', page=None, **opt):
    """history without the known effects, horizon to ask for, and the function that puts the effects back"""
    o = {**OPT, **opt}; y = np.asarray(y, float); n = len(y); sec = _sec(freq); v = y[np.isfinite(y)]
    if page is None or sec is None or len(v) < 4 or np.ptp(v) == 0: return y, H, lambda q: q
    tz = page.get('tz') or index_tz; undo = []; H2 = H; first = start
    # 1. wall clock: put the history and the horizon on the clock that people read
    if o['clock'] and page['clock'] == 'wall' and sec < DAY and 3600 % sec == 0:
        off = _offsets(start, sec, -n, H, index_tz, tz); ref = off[n]; w = np.arange(-n, H)+np.round((off-ref)/sec).astype(int)
        if (off != ref).any():
            x = np.full(n, np.nan); c = np.zeros(n); t = np.zeros(n); j = w[:n]+n; ok = (j >= 0) & (j < n) & np.isfinite(y); np.add.at(t, j[ok], y[ok]); np.add.at(c, j[ok], 1); x[c > 0] = t[c > 0]/c[c > 0]
            gap = np.flatnonzero(c == 0); near = lambda i: np.isfinite(y[max(0, i-2*3600//sec):i+2*3600//sec]).any()
            good = np.flatnonzero(np.isfinite(x))
            for i in gap:
                if near(i) and len(good): x[i] = np.interp(i, good, x[good])                 # the hour that the clocks jumped over
            y = x; f = np.maximum(w[n:], 0); H2 = int(f.max())+1; undo.append(lambda q: q[:, f])
        first = start+dt.timedelta(seconds=float(ref))
    elif sec < DAY:
        first = start+dt.timedelta(seconds=float(_offsets(start, sec, 0, 1, index_tz, tz)[0]))
    utc = start.replace(tzinfo=ZoneInfo(index_tz)).astimezone(dt.timezone.utc).replace(tzinfo=None); idx = np.arange(-n, H2); pos = v.min() >= 0 or bool(page['sun'] and v.min() >= -.02*np.quantile(v, .95)); ratio = page['scale'] == 'ratio'
    if pos and v.min() < 0: y = np.where(y < 0, 0., y)                                         # light sensors read slightly below zero at night
    typ = np.nanmean(np.abs(y[-min(n, 28*DAY//sec):])) if np.isfinite(y[-min(n, 28*DAY//sec):]).any() else np.abs(v).mean()
    # 2. tide
    if o['tide'] and page['tide'] and sec < DAY:
        p = _tide(y, sec, H2)
        if p is not None: y = y-p[:n]; undo.append(lambda q, p=p[n:]: q+p); pos = False
    # 3. sunlight: the clear-sky curve of that place, for the whole day (sun = 1) or also for the shape within the day (sun = 2)
    if o['sun'] and page['sun'] and sec < DAY and pos:
        s = DAY//sec; S = _sunlight(utc, sec, np.arange(-n-s, H2+s), *page['sun']); cs = np.r_[0, np.cumsum(S)]; i = np.arange(s, n+H2+s); E = cs[i+s-s//2]-cs[i-s//2]; S = S[s:-s]
        E = np.maximum(E, .02*E.max()); g = E/s if o['sun'] == 1 else S+o['floor']*E/s; r = np.log(g/g[n:].mean()); y = y*np.exp(-r[:n])
        undo.append(lambda q, r=r[n:], d=S[n:] <= 0: np.where(d, np.minimum(q*np.exp(r), q), q*np.exp(r)))
    # 4. season of the year
    if o['season'] and np.any(page['months']):
        c = o['season']*_season(page['months'], _doy(first, sec, idx)); c = c-c[n]
        if ratio and pos: y = y*np.exp(-c[:n]); undo.append(lambda q, c=c[n:]: q*np.exp(c))
        else: c = c*typ if ratio else c; y = y-c[:n]; undo.append(lambda q, c=c[n:]: q+c)
    # 5. special days
    if o['days'] and page['days'] and DAY % sec == 0:
        s = DAY//sec; a = (first.hour*3600+first.minute*60+first.second)//sec; d0 = first.date(); wd = lambda i: (d0.weekday()+i) % 7; e = .05*max(np.median(np.abs(v)), .2*np.abs(v).mean())+1e-9*np.abs(v).max()+1e-300
        E = {(d-d0).days: x for d, x in page['days'].items()}; off = set(E); N = min((n+a)//s, 7*(o['weeks']+1)); L = lambda x: np.log(np.maximum(x, 0)+e) if pos else x
        T = _table(L(y), a, s, N) if N > 0 else np.full((1, s), np.nan); G = {}; day = (idx+a)//s; slot = (idx+a) % s
        def effect(i):
            p, l = E[i]; w = wd(i); h = np.full(s, o['times']*l if pos else 0.)
            for r in range(7):
                if p[r] and r != w:
                    if (w, r) not in G: G[w, r] = _gap(T, wd, off, w, r, o['weeks'])
                    h = h+o['like']*p[r]*G[w, r]
            return o['days']*h
        def normal(i):
            """what day i of the history would have looked like: the nearest ordinary days with the same weekday"""
            r = sorted((abs(b-i), b) for b in range(-N, 0) if (b-i) % 7 == 0 and b not in off and np.isfinite(T[b+N]).mean() > .5)[:3]
            return np.nanmean([T[b+N] for _, b in r], 0) if r else None
        k = 1.
        if o['gain']:                                                                        # how strongly this series reacted to the special days that are already past
            A = B = 0.
            for i in off:
                if -N <= i < 0 and np.isfinite(T[i+N]).mean() > .5:
                    h = effect(i); r = normal(i)
                    if r is not None and np.abs(h).mean() > .03:
                        d = np.clip(T[i+N]-r, -3, 3); g = np.isfinite(d); A += (d[g]*h[g]).mean(); B += (h[g]**2).mean()
            k = float(np.clip((A+o['gain'])/(B+o['gain']), 0, o['gmax']))
        u = np.zeros(n+H2); wide = np.zeros(n+H2)
        for i in off:
            c = day == i
            if c.any(): h = k*effect(i); u[c] = h[slot[c]]; wide[c] = o['widen']*min(1, np.abs(h).mean()*3)
        if o['past'] == 'fill':                                                              # history: put an ordinary day in the place of a special one
            y = y.copy()
            for i in off:
                c = np.flatnonzero(day[:n] == i)
                if len(c) and -N <= i < 0 and np.abs(u[c]).mean() > .03:
                    r = normal(i)
                    if r is not None: w = r[slot[c]]; w = np.maximum(np.exp(w)-e, 0) if pos else w; y[c] = np.where(np.isfinite(y[c]) & np.isfinite(w), w, y[c])
            u[:n] = 0
        elif not o['past']: u[:n] = 0
        if np.any(u):
            y = np.where(u[:n] != 0, np.maximum((np.maximum(y, 0)+e)*np.exp(-u[:n])-e, 0) if pos else y-u[:n], y)
            def fix(q, u=u[n:], k=wide[n:]):
                x = np.where(u != 0, np.maximum((np.maximum(q, 0)+e)*np.exp(u)-e, 0) if pos else q+u, q); return x[4]+(x-x[4])*(1+k)
            undo.append(fix)
    def back(q):
        for f in undo[::-1]: q = f(q)
        return np.sort(q, 0)
    return y, H2, back
