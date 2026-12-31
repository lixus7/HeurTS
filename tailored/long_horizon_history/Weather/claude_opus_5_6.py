"""Jena weather. A normal curve (level of the season + daily shape of days with the same sun) comes from the long past; the last five days say how far we are from it;
how fast that departure is forgotten is a small regression on the past of the same series. Vapour is modelled as the dew point it stands for. The result is averaged with
base, which keeps most weight on the first day. For heat and light base is itself averaged with what it says from the last five days alone."""
import datetime as dt
import numpy as np
import base

T0, D0, P0 = 10.2, 5.0, 989.5  # yearly means of air temperature, dew point, pressure: only for the shape of the year
WFAR, WTAU = .55, 1.  # weight of base far out, days until it is reached
SHORT = .3  # share of the five-day view of base for heat and light
HOT = ('air temp', 'potential', 'logger', 'satu', 'short', 'photo', 'maximum photo')
VAP = {'satu': 1., 'actu': 1., 'spec': P0/622, 'water vapour conc': P0/1000}  # factor to a vapour pressure
BAND, RIDGE = 6., .002  # degrees of sun height for the daily shape, ridge
WIN, WSUN = (3, 12, 36, 144, 432, 720), (36, 144, 720)  # windows of the recent departures, steps; radiation says little within an hour or two
LEAD = np.unique(np.geomspace(1, 720, 18).round())
_M = {}


def season(name, day):
    return base._A._season(base.CARD[name]['months'], day)


def es(t):  # saturation vapour pressure over water (Magnus)
    return 6.11*np.exp(17.62*t/(243.12+t))


def dew(e):  # the inverse
    x = np.log(np.maximum(e, .3)/6.11); return 243.12*x/(17.62-x)


def vap(name): return next((v for k, v in VAP.items() if name.startswith(k)), 0.)


def normal(name, day):
    """shape of the year, daily mean up to a constant (a factor for ratio series) that comes from the past; heat and moisture follow from temperature, dew point and pressure"""
    k = name.split(' (')[0]; T = T0+season('air temperature (degC)', day); D = D0+season('dew point (degC)', day)
    E, X = 1.04*es(D), 1.04*es(T)  # a little above es(mean) because es is convex
    if 'radiation' in k: return np.exp(1.15*season('short wave downward radiation (W/m2)', day))
    if vap(name): return T if name[:4] == 'satu' else D
    d = {'dew point': D, 'water vapour pressure deficit': X-E, 'air density': (P0-.378*E)*1e5/287.05/(T+273.15), 'relative humidity': season(name, day)}
    return d[k] if k in d else T if 'temperature' in k else 0.*day


def sun(day):
    return -23.44*np.cos(2*np.pi*(day+9)/365.25)  # declination


def ratio(name):
    return any(k in name for k in ('radiation', 'deficit'))


def clean(y):
    y = np.array(y, float); bad = ~(y > -900)
    if bad.any() and not bad.all(): y = np.interp(np.arange(len(y)), np.flatnonzero(~bad), y[~bad])
    return y


def clear(day):
    """clear sky curve of every day at 144 slots"""
    return base._A._sunlight(dt.datetime(2019, 12, 30, 23), 600, (np.asarray(day)[:, None]*144+np.arange(144)).astype(int), 50.91, 11.57)


def curve(name, day, slot, f):
    """normal value at a day of the year (fractional) and a slot of the day"""
    L = normal(name, day); L = L*f['off'] if f['r'] else L+f['off']
    d = np.floor(day); u, i = np.unique(d, return_inverse=True); g = f['sun'][None]-sun(u)[:, None]; g = np.abs(g); g = np.maximum(g-g.min(1)[:, None], 0)/BAND
    w = np.exp(-g**2/2)*f['ok']; A = (w@f['shape'])/w.sum(1)[:, None]
    if 'radiation' in name: o = clear(u); e = .02*o.max(); A = A*(o+e)/((w@f['clear'])/w.sum(1)[:, None]+e); A = A/A.mean(1)[:, None]
    A = A[i, slot]
    return L*A if f['r'] else L+A


def feats(cy, cN, cs, s0, p, W):
    """departures from normal over the last windows before p, relative for ratio series"""
    return np.stack([((cy[p]-cy[p-w])-(cN[p]-cN[p-w]))/np.maximum(cs[p]-cs[p-w], .3*w*s0) for w in W], -1)


def fit(name, past):
    k = (past.get('key'), name)
    if k in _M: return _M[k]
    if len(_M) > 200: _M.clear()
    y0 = np.asarray(past['series'][name], float); F = past['first']; F = F[name] if isinstance(F, dict) else F; hole = ~np.isfinite(y0); y = clean(y0); v = vap(name); y = dew(y*v) if v else y; m = 144; n = len(y)
    a = (F.hour*60+F.minute)//10; t = np.arange(n)+a; slot = t % m; day = (F-dt.datetime(F.year, 1, 1)).days+1+t/m; r = ratio(name)
    z = np.full((n+a+m-1)//m*m, np.nan); z[a:a+n] = np.where(hole, np.nan, y); Z = z.reshape(-1, m); ok = np.isfinite(Z).all(1); Z = np.where(ok[:, None], Z, 0.); D = Z.mean(1); dd = np.floor(day[0])+np.arange(len(Z)); L = normal(name, dd+.5)
    f = dict(r=r, win=WSUN if 'radiation' in name else WIN, sun=sun(dd), ok=ok*1.)
    if r: f['off'] = D[ok].sum()/L[ok].sum(); f['shape'] = Z/L[:, None]/f['off']
    else: f['off'] = (D-L)[ok].mean(); f['shape'] = Z-D[:, None]
    if 'radiation' in name: f['clear'] = clear(dd)
    N = curve(name, day, slot, f); s = np.maximum(N, 0) if r else np.ones(n); s0 = s.mean(); C = lambda x: np.r_[0, np.cumsum(x)]
    cy, cN, cs, ch = C(y), C(N), C(s), C(hole); P = np.arange(720, n-6, 13); P = P[ch[P]-ch[P-720] == 0]; X = feats(cy, cN, cs, s0, P, f['win']); B = []
    e = y-N
    for h in LEAD:
        q = P+int(h)-1; g = q < n; g[g] &= ~hole[q[g]]; q = q[g]; x = X[g]*s[q][:, None]; G = x.T@x/len(q); v = np.trace(G)/len(f['win'])
        b = np.linalg.solve(G+RIDGE*v*np.eye(len(f['win'])), x.T@e[q]/len(q)); B.append(b)
    f['B'] = np.array(B); f['s0'] = s0; f['conv'] = np.exp((.065*np.std(e[~hole]))**2/2)  # es of a mean is below the mean of es
    _M[k] = f
    return f


def model(y, H, start, name, f):
    v = vap(name); y = dew(y*v) if v else y; n = 720; y = np.r_[np.full(max(0, n-len(y)), y.mean()), y][-n:]; a = (start.hour*60+start.minute)//10; t = np.arange(-n, H)+a; slot = t % 144; day = (start-dt.datetime(start.year, 1, 1)).days+1+t/144
    N = curve(name, day, slot, f); s = np.maximum(N, 0) if f['r'] else np.ones(n+H); C = lambda x: np.r_[0, np.cumsum(x)]
    x = feats(C(y), C(N[:n]), C(s[:n]), f['s0'], np.array([n]), f['win'])[0]; h = np.arange(1, H+1); B = np.stack([np.interp(np.log(h), np.log(LEAD), b) for b in f['B'].T], -1)
    c = N[n:]+s[n:]*(B@x); return es(c)*f['conv']/v if v else c


def far_view(y, H, m, freq, start, name, past):
    """base; when the older history that it fetches holds -9999, it gets the same history cleaned"""
    try:
        F = past['first']; F = F[name] if isinstance(F, dict) else F; s = past['series'][name]; a = round((start-F).total_seconds()/600)-len(y); old = s[max(0, a-8192+len(y)):max(a, 0)]
        if 0 < a <= len(s) and (old < -900).any(): return np.asarray(base._b0(np.r_[clean(old), y], H, m, freq, start, name), float)
    except Exception: pass
    return np.asarray(base.base(y, H, m, freq, start, name), float)


def predict(y, H, m, freq, start, name, past):
    y = clean(y); b = far_view(y, H, m, freq, start, name, past)
    try:
        if name.startswith(('carbon', 'duration')): return b
        p = b.mean(0)
        if name.startswith(HOT): p = (1-SHORT)*p+SHORT*np.asarray(base._b0(y[-720:], H, m, freq, start, name), float).mean(0)  # _b0: base without the older history
        far, tau = (.1, .3) if 'rain' in name else (WFAR, WTAU)
        c = 0*p if 'rain' in name else model(y, H, start, name, fit(name, past))  # rain is mostly zero: far out only a part of base is left
        w = far+(1-far)*np.exp(-np.arange(1, H+1)/144/tau)
        c = w*p+(1-w)*c
        lo = 0. if ratio(name) or any(k in name for k in ('humidity', 'vapour', 'wind', 'rain')) else -np.inf; hi = 100. if 'relative' in name else 360. if 'direction' in name else np.inf
        c = np.clip(c, lo, hi); d = b-b.mean(0); k = np.ones(H)  # keep the mean at c while the lines stay inside the limits
        if lo == 0: k = np.minimum(k, c/np.maximum(-d[0], 1e-9))
        if hi < 1e9: k = np.minimum(k, (hi-c)/np.maximum(d[-1], 1e-9))
        q = np.sort(c+d*k, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
