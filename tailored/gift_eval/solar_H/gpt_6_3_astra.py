import numpy as np
from scipy.ndimage import map_coordinates, spline_filter1d
import base

Q = np.arange(1, 10) / 10
hour = np.arange(24)


def solar(day):
    # Equation of time (hours), declination and daylight at central Alabama.
    # Noon refers to the index of an hourly bin, in fixed UTC-6.
    a = 2 * np.pi * (day - 80) / 365
    eq = (9.87*np.sin(2*a) - 7.53*np.cos(a) - 1.5*np.sin(a)) / 60
    dec = -.409 * np.cos(2*np.pi*(day+10)/365)
    half_day = np.arccos(-np.tan(.57)*np.tan(dec))
    amp = np.cos(dec) * np.exp(-.16/np.cos(.57-dec))
    return 11.3-eq, half_day**.8, amp, dec


def quantile(x, w, levels):
    order = np.argsort(x)
    w = w[order]
    s = np.cumsum(w)
    return np.interp(levels*s[-1], s-w/2, x[order])


def forecast(y, H, start, b):
    a = start.hour
    n = (len(y)-a)//24
    nd = (a+H+23)//24
    window = 25
    if n < window:
        raise ValueError
    x = y[len(y)-a-24*n:len(y)-a].reshape(n, 24)
    good = np.isfinite(x)
    if good.mean() < .9:
        raise ValueError
    x = np.where(good, x, 0)
    top = x.max()
    if top <= 0:
        return np.zeros((9, H))
    x = x/top
    d = np.arange(-n, nd)
    noon, width, amp, dec = solar(d+start.timetuple().tm_yday-1)
    spl = spline_filter1d(x, axis=1).ravel()

    # Resample each source day j in the solar coordinates of day i.
    def align(i, j):
        u = (hour-noon[i,None])*width[j,None]/width[i,None]+noon[j,None]
        idx = 24*j[:,None] + np.clip(u, 0, 23)
        v = map_coordinates(spl, [idx], prefilter=False)
        return v * (amp[i]/amp[j])[:,None]

    def interpolate(days, knots, values):
        return np.array([np.interp(days, knots, v) for v in values.T]).T

    # Estimate the high-output curve on a grid, using only complete past days.
    kn = np.unique(np.r_[np.arange(0,n,6), n-1])
    left = np.clip(kn-window//2, 0, n-window)
    js = (left[:,None]+np.arange(window)).ravel()
    aligned = align(np.repeat(kn, window), js).reshape(len(kn), window, 24)
    cap = interpolate(np.arange(n), kn, np.quantile(aligned, .9, axis=1))
    r = np.clip(x/np.maximum(cap, .01), 0, 1.15)

    # Fit residual seasonality of clear-day energy after solar normalization.
    energy = cap.sum(1)/(width[:n]*amp[:n])
    if energy.mean() <= 0:
        raise ValueError
    angle = 2*np.pi*d/365
    basis = np.c_[np.sin(angle), np.cos(angle)]
    basis -= basis[:n].mean(0)
    X = basis[:n]
    coef = np.linalg.solve(X.T@X + 5*np.eye(2), X.T@energy)
    amp *= 1 + np.clip(basis@coef/energy.mean(), -.2, .2)

    def clear(t):
        w = np.exp(-.5*((dec[:n]-dec[t])/.09)**2) + 50*np.exp(d[:n]/12)
        v = align(t, np.arange(n))
        return [quantile(col, w, .88) for col in v.T]

    knots = np.unique(np.r_[np.arange(n,n+nd,6), n+nd-1])
    c = interpolate(n+np.arange(nd), knots, np.array([clear(t) for t in knots]))
    c[c < .01] = 0

    # Distribution of observed / clear output, pooled over similar hours.
    def climate(t):
        return np.exp(-.5*((dec[:n]-dec[t])/.15)**2) + .02

    mask = good & (cap > .025)
    order = np.argsort(r[mask])
    rr = r[mask][order]
    days, hrs = np.array(np.where(mask))[:,order]
    mid = nd//2
    wt = np.exp(-.5*((hrs-hour[4:20,None])/2)**2
                -.5*((c[mid,4:20,None]-cap[days,hrs])/.3)**2)

    def factors(w):
        weights = wt*w[days]
        s = np.cumsum(weights, axis=1)
        fac = np.zeros((9,24))
        for k, u in enumerate(s-weights/2):
            fac[:,k+4] = np.interp(Q*s[k,-1], u, rr)
        return fac

    q = c[None,:,:] * factors(climate(n+mid))[:,None,:]

    # Condition tomorrow on late sunshine, cloud trend and preceding day.
    tail = (cap > .03)*np.exp(hour-16)
    z = (tail*r).sum(1)/tail.sum(1).clip(.01)
    e = x.sum(1)/cap.sum(1).clip(.01)
    prev = np.r_[e[0], e[:-1]]
    w = climate(n)

    def next_day(last, level, before):
        dist = (z-last)**2 + ((z-e)-(last-level))**2/4 + (prev-before)**2/6
        sim = np.r_[0, np.exp(-.5*dist[:-1]/.18**2)]
        return factors(w*(sim+4/w.sum()))

    q[:,0] = c[0]*next_day(z[-1], e[-1], prev[-1])
    if a:
        # During daylight also condition on the observed part of today.
        obs = y[-a:]/top
        known = np.flatnonzero((c[0,:a] > .03) & np.isfinite(obs))
        if known.size:
            recent = known[-2:]
            idx = np.clip(obs[recent]/c[0,recent], 0, 1.15)
            dist = ((r[:,recent]-idx)**2).mean(1)
            sim = w*np.exp(-.5*dist/.15**2)
            for k in range(a, 20):
                local = quantile(r[:,k], sim+.02*w, Q)
                q[:,0,k] += np.exp(-(k-a)/4)*(c[0,k]*local-q[:,0,k])
            if a >= 15 and nd > 1:
                level = obs[known].sum()/c[0,known].sum()
                q[:,1] = c[1]*next_day(idx.mean(), level, e[-1])

    q = q.reshape(9,-1)[:,a:a+H]
    # Stabilize the middle of a skewed distribution; preserve the tails.
    shift = .15*(q.mean(0)-q[4])
    if b is not None:
        shift += .4*(b[4]/top-q[4])/(1+np.arange(H)//24)
    q += shift*np.exp(-((Q[:,None]-.5)/.18)**2)
    q[:,c.ravel()[a:a+H] == 0] = 0
    return np.sort(np.clip(q, 0, 1), axis=0)*top


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if not np.any(np.isfinite(y) & (y > 0)):
        return np.zeros((9, H))
    b = None
    try:
        if H == 48:
            b = base.base(y, H, m, freq, start, name)
        q = forecast(y, H, start, b)
        if np.isfinite(q).all():
            return q
    except Exception:
        pass
    if b is None:
        b = base.base(y, H, m, freq, start, name)
    return np.sort(np.nan_to_num(b), axis=0)
