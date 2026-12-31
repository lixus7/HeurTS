import datetime as dt
import numpy as np
import base

P = np.arange(1, 10) / 10


def _high_state(x, H, b):
    # For stepped loads, transfer only the change from the current high state.
    n = len(x)
    if (n < 420 or np.median(abs(np.diff(x[-365:]))) > .02
            or np.max(abs(x[-90:])) > .7):
        return b
    now = np.median(x[-7:])
    excess = now - np.median(x[-365:])
    if excess <= 0:
        return b
    change = []
    for lag in range(365, n-42, 365):
        ix = n-lag + np.arange(-14, H)[:, None] + np.arange(-10, 11)
        path = np.median(x[ix], axis=1)
        change.append(path[14:] - np.median(path[:14]))
    target = np.exp(now + np.clip(np.median(change, 0), -.5, .5)) - .1
    return b + min(1, excess/.3) * (target - b[4])


def _seasonal(x, start, b):
    n, H = len(x), b.shape[1]
    t = np.arange(-n, H)
    wd = (t + start.weekday()) % 7
    w = np.eye(7)[wd]
    # With little history, favour smooth cycles peaking in summer or winter.
    age = np.clip((n-280)/600, 0, 1)
    phase = (start - dt.date(start.year, 7, 28)).days
    f = (2*np.pi/365.25) * (t[:, None] + phase)
    k = np.arange(1, 5)
    decay = k**(age-2)
    annual = np.c_[np.cos(f*k)*decay, np.sin(f*k)*decay*(.2+.8*age)]
    drift = np.tanh((t[:, None] + np.arange(90, n, 120))/50)
    X = np.c_[w, annual, .2*drift, .5*w*np.cos(f), .25*w*np.sin(f),
              np.full(len(t), 10.)]
    A = X[:n]
    recency = np.exp(t[:n]/730)
    weight = recency
    for _ in range(5):
        weighted = A.T * weight
        coef = np.linalg.solve(weighted @ A + 3*np.eye(A.shape[1]), weighted @ x)
        err = x - A @ coef
        s = np.median(abs(err)) + .001
        weight = recency / np.maximum(1, (err/(3*s))**2)

    year = annual @ coef[7:15]
    trend = .2*drift @ coef[15:15+drift.shape[1]]
    fit = X @ coef
    week = fit - year - trend
    confidence = np.clip(year[-365:].std()/(s+.01)-.2, 0, 1)
    if (np.std(x[-90:]) > .4 or np.mean(abs(x) > .7) > .1
            or np.std(week[-7:]) > .3 or confidence == 0):
        q = _high_state(x, H, b)
    else:
        # Separate a persistent change of level from short-lived shocks.
        e = np.clip(err, -4*s, 4*s)
        rho = np.clip(e[1:] @ e[:-1] / (e @ e + 1e-9), 0, .95)
        carry = rho**np.arange(1, H+1)
        gap = np.median((err+trend[:n])[-42:]) - trend[n:]
        level = .5*np.clip(gap, -3*s, 3*s) + .2*np.median(e[-21:])
        mu = fit[n:] + level + (e[-1]-level)*carry

        # Empirical errors, pooled across similar seasons and weekdays.
        order = np.argsort(err)
        near = recency*np.exp(1.8*(np.cos((t[:n]-H/2)*2*np.pi/365.25)-1))
        def quantiles(j):
            u = (near*(1+9*w[:n, j]))[order]
            return np.interp(P*u.sum(), np.cumsum(u)-u/2, err[order])
        spread = np.array([quantiles(j) for j in range(7)]).T[:, wd[n:]]
        q = np.maximum(0, np.exp(mu + spread*np.sqrt(1-carry**2)) - .1)
        q = b + confidence*(q-b)
    return b + (.55+.35*age)*(q-b)


def _christmas(x, dates, q):
    # Compare a holiday with ordinary instances of the same weekday.
    n = len(x)
    def effects(month, day):
        result = []
        for year in range(dates[0].year, dates[0].year-5, -1):
            i = n + (dt.date(year, month, day) - dates[0]).days
            if 0 <= i < n:
                near = i + 7*np.array([-4, -3, -2, 2, 3, 4])
                near = near[(near >= 0) & (near < n)]
                if len(near) >= 2:
                    result.append(x[i] - np.median(x[near]))
        return result

    idx = np.arange(len(dates))
    for j, d in enumerate(dates):
        if (d.month, d.day) not in ((12,24), (12,25), (12,26), (12,31), (1,1)):
            continue
        r = effects(d.month, d.day)
        major = d.day in (1, 25)
        if major:
            r = r*2 + (effects(1, 1) if d.day == 25 else effects(12, 25))
        if r:
            size = np.clip(np.median(r), -2, .5)
            ref = np.median(q[:, ((idx-j)%7 == 0) & (idx != j)], axis=1)
            factor = .9 if major else .6
            q[:, j] += factor*((ref+.1)*np.exp(size) - .1 - q[:, j])
    return q


def _vacation(y, dates, q):
    # Factories with a quiet Sunday and repeated multi-day summer closures.
    n, H = len(y), len(dates)
    if n < 392 or dates[0].month not in (7, 8, 9, 11, 12):
        return q
    w = y[-112:].reshape(-1, 7)
    scale = np.quantile(w, .75)
    normal = np.median(w, axis=0)
    if (scale <= 0 or normal[6-dates[0].weekday()] > .55*scale
            or np.median(normal) < .7*scale or normal.max() < .8*scale):
        return q
    h = np.arange(-28, H)
    profiles = []
    for lag in range(364, n-27, 364):
        seg = y[n-lag-28:n-lag+H+28]
        high = np.quantile(seg, .75)
        if high > 0:
            ix = 28 + h[:, None] + np.arange(-3, 4)
            profiles.append(np.median(seg[ix.clip(0)], axis=1)/high)
    if not profiles:
        return q
    level = np.median(profiles, axis=0)
    if level.min() >= .5:
        return q
    on = np.quantile(w, P, axis=0)[:, np.arange(H)%7]
    if dates[0].month in (8, 9) and (w[-4:] < .5*scale).mean() > .45:
        q = .25*q + .75*on
    level = level[-H:]
    prob = np.clip((.7-level)/.4, 0, 1)
    prob *= [d.month == 8 or (d.month == 12 and d.day >= 20) for d in dates]
    off = np.minimum(on, scale*level)
    return q + np.clip(prob*1.6 - P[:, None], 0, .9)*(off-q)


def model(y, H, start, b):
    b = np.maximum(b, 0)
    # The summer peak, autumn decline and year-end closures are the
    # supported regime. The winter/spring transition was less consistent.
    if start.month < 6 or H < 14:
        return b
    y = np.asarray(y, float)[-1461:]
    if not np.isfinite(y).any():
        return b
    y = y[np.argmax(np.isfinite(y)):]
    if len(y) < 180 or not np.isfinite(y).all() or y.min() < 0:
        return b
    z = np.median(y[-90:])
    if z <= 0:
        return b
    x = np.log(.1 + y/z)
    dates = [start.date() + dt.timedelta(days=i) for i in range(H)]
    q = _seasonal(x, dates[0], b/z)
    q = _christmas(x, dates, q)
    return np.sort(np.maximum(0, _vacation(y, dates, q*z)), axis=0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = model(y, H, start, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return b
