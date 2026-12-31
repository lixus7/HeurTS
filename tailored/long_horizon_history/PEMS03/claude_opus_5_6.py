"""PEMS03: five-minute freeway counts. past gives each station its own week; the last 720 steps say how far it is off now.
Several candidate weeks (own long, own recent, network, best matching other stations) each get a small Gaussian process on
log(count/profile); they are averaged by how well each explains the window, so a station that changed shape is followed.
The result is averaged with base, which now sees four weeks: the two make partly different errors."""
import numpy as np, datetime as dt
import base

MIX = .4                                                    # Veterans Day: share of a Saturday in a Monday
NODES = [2, 7, 12, 18, 23]                                  # hours for the two curves below (common sense, not in the history)
THANKS = [.8, 1., .92, .78, .9]                             # Thanksgiving / Sunday
BLACK = [.85, 1.05, 1., .9, .9]                             # the day after / Saturday
HOL = {dt.date(2018, 9, 3), dt.date(2018, 11, 12), dt.date(2018, 11, 21), dt.date(2018, 11, 22), dt.date(2018, 11, 23)}
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])
B = 12                                                      # the Gaussian process works on hourly means
CLOCK = SHORT = .01; WIDTH, CROSS, HOURS, NOISE = 2., .5, 3., .002   # variances of log deviations, hours
LATE, HDAY, LOW = 21, .02, -2.5                             # days in the recent week; variance shared within one holiday; log deviation of a dead detector
NEAR, TEMPER, OWN = 3, .1, 1.                               # other stations tried; softening and head start of the weights
_C = {}


def _week(D, w):
    """(stations, 7, 288) typical week; Monday to Thursday borrow half from each other; smoothed over 15 minutes"""
    wd = np.median(D[:, w < 4], 1); M = []
    for i in range(7):
        m = np.median(D[:, w == i], 1) if (w == i).any() else wd
        M.append(m if i > 3 else .5*m+.5*wd)
    M = np.array(M).transpose(1, 0, 2).reshape(len(D), -1)
    return ((np.roll(M, 1, 1)+M+np.roll(M, -1, 1))/3).reshape(-1, 7, 288)+.3


def _setup(past):
    N = list(past['series']); X = np.array([np.asarray(past['series'][k], float) for k in N]); f = past['first']; f = f[N[0]] if isinstance(f, dict) else f
    n = X.shape[1]//288; D = X[:, :n*288].reshape(len(N), n, 288); d = [f.date()+dt.timedelta(i) for i in range(n)]
    w = np.array([x.weekday() for x in d]); ok = np.array([x not in HOL for x in d]); late = ok & (np.arange(n) >= n-LATE)
    A = _week(D[:, ok], w[ok]); U = A/A.mean((1, 2), keepdims=True)
    return dict(ix={k: i for i, k in enumerate(N)}, A=A, R=_week(D[:, late], w[late]), U=U, net=U.mean(0), s2=(np.diff(X, 2, axis=1)**2).mean(1)/6)


def _along(W, day0, dn, sl, wd):
    """read a week (.., 7, 288) along the time axis, holidays rewritten"""
    p = W[..., wd, sl].copy(); hr = sl/12
    for i in np.unique(dn):
        d = day0+dt.timedelta(int(i))
        if d not in HOL or d.month == 9 and d.day != 3: continue
        c = dn == i; s = sl[c]; h = hr[c]
        if d.month == 9: q = W[..., 6, s]
        elif d.day == 12: q = W[..., 0, s]**(1-MIX)*W[..., 5, s]**MIX
        elif d.day == 21: q = W[..., 4, s]                  # a getaway day, like a Friday
        elif d.day == 22: q = W[..., 6, s]*np.interp(h, NODES, THANKS)
        else: q = W[..., 5, s]*np.interp(h, NODES, BLACK)
        p[..., c] = q
    return p


def _hour(x): return x.reshape(x.shape[:-1]+(-1, B)).mean(-1)


def _own(y, H, start, name, past):
    if past['key'] not in _C: _C.clear(); _C[past['key']] = _setup(past)
    P = _C[past['key']]; j = P['ix'][name]; n = len(y)//B*B; y = y[-n:]; K = -(-H//B)*B; k = n//B
    g = np.arange(-n, K)+start.hour*12+start.minute//5; sl = g % 288; dn = g//288; wd = (start.weekday()+dn) % 7; day0 = start.date()
    t = slice(1, n, 3); F = _along(P['U'], day0, dn[t], sl[t], wd[t]); e = -(F@y[t])**2/(F*F).sum(1); e[j] = np.inf
    W = np.array([P['A'][j], P['R'][j], P['net']]+[P['U'][i] for i in np.argsort(e)[:NEAR]]); p = _along(W, day0, dn, sl, wd)
    yb = _hour(y); p *= yb.mean()/_hour(p[:, :n]).mean(1)[:, None]; pb = _hour(p); c = _hour(g/12.); h = c % 24
    off = np.array([d.weekday() > 4 or d in HOL and d.day in (3, 22, 23) for d in (day0+dt.timedelta(int(i)) for i in dn[B//2::B])])
    dh = np.abs(h[:, None]-h[None, :k]); dh = np.minimum(dh, 24-dh); dc = np.abs(c[:, None]-c[None, :k])
    Q = 1+SHORT*np.exp(-dc/HOURS)+CLOCK*np.exp(-.5*(dh/WIDTH)**2)*np.where(off[:, None] == off[None, :k], 1, CROSS)
    dd = np.floor(c/24); hol = np.array([day0+dt.timedelta(int(i)) in HOL for i in dd])      # a holiday off its guess says little about other days
    Q = Q+HDAY*(hol[:, None] & (dd[:, None] == dd[None, :k])); u = ~hol[:k] if (~hol[:k]).sum() > 11 else slice(None)
    z = np.log((yb+1)/(pb[:, :k]+1)); mu = np.median(z[:, u], 1)[:, None]; z = z-mu
    dead = (z < LOW).all(0); I = np.arange(k); v = NOISE+P['s2'][j]/B/(pb[:, :k]+1)**2+1e6*(dead & ~dead[-1])      # an outage that is over does not count
    for it in (0, 1):                                       # second pass: hours that fit badly (incidents, dropouts) count less
        A = np.repeat(Q[None, :k], len(p), 0); A[:, I, I] += v; Ki = np.linalg.inv(A); al = (Ki@z[..., None])[..., 0]
        if not it: v = v*np.maximum(1, al*al/Ki[:, I, I]/9)
    r = np.clip(al@Q[k:].T+mu, LOW, 2); x = (np.arange(H)+.5)/B-.5
    f = np.array([np.interp(x, np.arange(K//B), u) for u in r]); out = np.maximum((p[:, n:n+H]+1)*np.exp(f)-1, 0)
    l = TEMPER*(.5*np.linalg.slogdet(Ki)[1]-.5*(z*al).sum(1)); l[:2] += OWN; w = np.exp(l-l.max()); m = w/w.sum()@out
    return m, np.sqrt(P['s2'][j]+(.12*m)**2)


def predict(y, H, m, freq, start, name, past):
    y = np.asarray(y, float); b = base.base(y, H, m, freq, start, name)
    try:
        p, s = _own(y, H, start, name, past); s = np.minimum(s, .7*p); q = np.sort(p+Z[:, None]*s, 0)
        if q.shape == (9, H) and np.isfinite(q).all() and p.max() < 3*y.max()+5: return np.sort((q+b)/2, 0)
    except Exception: pass
    return b
