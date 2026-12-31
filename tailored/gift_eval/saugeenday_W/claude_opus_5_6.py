"""Saugeen River weekly flow: base averaged (in logs) with a regression on the same season of all past years."""
import numpy as np, base
Q = np.arange(1, 10)/10
SHARE, THAW = .4, .4   # share of the seasonal regression, and what the snowmelt adds to it
PEAK, WIDE = 105, 35   # middle of the thaw (mid April) and its width, days
BW = 3.          # weeks, width of the window around the same time of year
RIDGE = 3.


def seasonal(y, H, start):
    """log quantiles (9,H): log flow h weeks ahead on this week, last week, four-week mean and place in the season"""
    n = len(y); g = np.isfinite(y); l = np.log(np.maximum(np.interp(np.arange(n), np.flatnonzero(g), y[g]), .1))
    c = np.r_[0, np.cumsum(l)]; a = np.arange(3, n)
    ph = ((7.*(a-(n-1))+182.625) % 365.25-182.625)/7/BW          # distance from today's date in the year
    k = (np.abs(ph) < 3) & (a+H < n); t = a[k]; ph = ph[k]; w = np.exp(-.5*ph**2)
    if len(t) < 200: raise ValueError('short history')
    F = lambda t: np.stack([l[t], l[t-1], (c[t+1]-c[t-3])/4], 1)
    P = np.c_[F(t)-F(np.array([n-1])), ph, ph**2]; Y = l[t[:, None]+np.arange(1, H+1)]; W = w.sum()
    mu = w@P/W; my = w@Y/W; Z = P-mu; G = (Z*w[:, None]).T@Z+RIDGE*np.diag([.3, .3, .3, 1, 1])
    b = np.linalg.solve(G, (Z*w[:, None]).T@(Y-my)); fit = my+Z@b; m = my-mu@b; r = Y-fit
    v = w[:, None]*np.exp(-.5*((fit-m)/(fit.std(0)+1e-9))**2)    # spread: from years that stood at a similar level
    o = np.argsort(r, 0); r = np.take_along_axis(r, o, 0); v = np.take_along_axis(v, o, 0); p = (np.cumsum(v, 0)-.5*v)/v.sum(0)
    return np.stack([m[h]+np.interp(Q, p[:, h], r[:, h]) for h in range(H)], 1)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            s = seasonal(np.asarray(y, float), H, start); d = start.timetuple().tm_yday+3+7.*np.arange(H)
            w = SHARE+THAW*np.exp(-.5*(((d-PEAK+182.6) % 365.25-182.6)/WIDE)**2)
            q = np.sort(np.exp(w*s+(1-w)*np.log(np.maximum(b, .1))), 0)
        if q.shape == b.shape and np.isfinite(q).all() and q.max() < 20*np.nanmax(y): return q
    except Exception: pass
    return b
