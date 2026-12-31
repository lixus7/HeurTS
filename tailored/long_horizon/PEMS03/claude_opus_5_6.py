"""PEMS03: five-minute freeway counts. 2.5 days of history never show the coming day type, so convert between day types.
count = network profile of that day type x level x exp(r); r is the station's own deviation, carried over by a small Gaussian process."""
import numpy as np, datetime as dt
from scipy.interpolate import CubicSpline, PchipInterpolator
import base

# hand-written network profiles, hour: value (rounded readings of the average over all stations)
WEEKDAY = {.5: .26, 2.5: .17, 4.5: .39, 6.5: 1.39, 7.5: 1.54, 10.5: 1.25, 16: 1.58, 18.5: 1.36, 20.5: .87, 23.5: .36}
FRI = {9: 1, 12.5: 1.1, 16.5: 1.02, 23: 1.45}                                                  # Friday / weekday
SAT = {1: 1.52, 3.5: .89, 6.2: .43, 9.5: .94, 11.5: 1.12, 16.5: .91, 20: 1.08, 23.5: 1.6}       # Saturday / weekday
SUN = {1.5: 1.05, 6.5: .64, 12: .94, 20.5: .93, 23.5: .62}                                    # Sunday / Saturday
VETERANS, THANKS, BLACK = .4, .85, .95     # share of a Saturday; level against a Sunday; level against a Saturday
SPECIAL = {dt.date(2018, 9, 3), dt.date(2018, 11, 12), dt.date(2018, 11, 22), dt.date(2018, 11, 23)}
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])


def _curve(k, ring=False):
    """log curve through the values; ratios may jump at midnight, the weekday profile may not"""
    h = np.array(sorted(k), float); v = np.log([k[x] for x in h]); t = (np.arange(288)+.5)/12
    return CubicSpline(np.r_[h, h[0]+24], np.r_[v, v[0]], bc_type='periodic')(t) if ring else PchipInterpolator(h, v)(np.clip(t, h[0], h[-1]))


_W = _curve(WEEKDAY, True); _F, _S, _U = map(_curve, (FRI, SAT, SUN))


def _day(d):
    """log profile of a date and whether it moves like a weekend"""
    if d in SPECIAL:
        if d.month == 9: return _W+_S+_U, 1
        if d.day == 12: return _W+VETERANS*_S, 0
        return (_W+_S+_U+np.log(THANKS), 1) if d.day == 22 else (_W+_S+np.log(BLACK), 1)
    if d == dt.date(2018, 11, 21): return _W+_F, 0                                            # Thanksgiving eve: a getaway day
    w = d.weekday(); return (_W, 0) if w < 4 else (_W+_F, 0) if w == 4 else (_W+_S, 1) if w == 5 else (_W+_S+_U, 1)


def _gp(y, H, start):
    B, e = 6, 3.; n = len(y)//B*B; y = y[-n:]; K = -(-H//B)*B; g = np.arange(-n, K)+start.hour*12+start.minute//5
    day = g//288; sl = g % 288; N = np.zeros(n+K); we = np.zeros(n+K); sp = np.zeros(n+K)
    for i in np.unique(day):
        c = day == i; d = start.date()+dt.timedelta(int(i)); p, w = _day(d); N[c] = np.exp(p[sl[c]]); we[c] = w; sp[c] = d in SPECIAL
    k = n//B; m = lambda x: x.reshape(-1, B).mean(1); yb = m(y); nb = m(N[:n]); L = yb.sum()/nb.sum()+1e-9
    z = np.clip(np.log((yb+e)/(nb*L+e)), -1.5, 1.5)
    c = m(g.astype(float)); h = c % 288/12; G = we[::B]; D = day[::B]; s = sp[::B]; o = np.ones(k)
    dh = np.abs(h[:, None]-h[None]); dh = np.minimum(dh, 24-dh); near = np.exp(-dh/3)
    a = 1+1.5*np.exp(-((h+10) % 24-12)**2/12)                                                 # stations differ most at night
    C = 1+a[:, None]*a[None]*near*(.04+.02*(G[:, None] == G[None]))+.01*np.exp(-np.abs(c[:, None]-c[None])/36)
    for u, v in ((7.5, 4), (17, 6)): p = np.exp(-(h-u)**2/v)*(G == 0); C = C+.08*p[:, None]*p[None]   # commuting direction
    C = C+.02*(D[:, None] == D[None])*s[:, None]*s[None]                                      # a holiday has its own level
    A = np.linalg.solve(C[:k, :k]+.005*np.eye(k), C[:k, k:]); r = A.T@z; v = np.maximum(np.diag(C)[k:]-(A*C[:k, k:]).sum(0), 0)+.005
    t = np.arange(H)+.5; x = (np.arange(K//B)+.5)*B; f = N[n:n+H]
    return np.maximum((f*L+e)*np.exp(np.interp(t, x, r))-e, 0), np.minimum(np.sqrt(np.interp(t, x, v)), .7)


def predict(y, H, m, freq, start, name):
    try:
        y = np.asarray(y, float); p, s = _gp(y, H, start); q = p*(1+Z[:, None]*s)
        if q.shape == (9, H) and np.isfinite(q).all() and p.max() < 3*y.max()+5: return np.sort(q, 0)
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
