"""Eight weekly quantile forecasts for Italian pasta sales."""
import numpy as np
import base

Q = np.arange(1, 10) / 10


def levels(y, H, start):
    n = len(y)
    # Persistent year-over-year differences allow more movement in the trend.
    z = np.log1p(y)
    recent = z[-104:]
    a = np.clip(recent, *np.quantile(recent, [.1, .8]))
    x = a[52:] - a[:52]
    x -= x.mean()
    ac = (x[1:] @ x[:-1]) / (x @ x + 1e-8)
    drift = .1 + .2 * np.clip(ac, 0, .6)

    # The Wednesday label ends the week. Separate the August vacation
    # from a broader hot season, whose effect varies greatly by product.
    t = np.arange(-n, H)
    day = (start.timetuple().tm_yday - 3 + 7*t) % 365.25
    angle = day * (2*np.pi / 365.25)
    vacation = np.exp(-.5 * ((day - 227) / 10)**2)
    summer = np.clip(np.minimum((day - 137)/40, (257 - day)/24), 0, 1)
    winter = .5 * np.cos(angle) - summer
    ramps = np.clip((t[:, None] + np.arange(1, n, 13))/13, 0, 1)
    X = np.column_stack([np.full(n+H, 10.), .04*np.cos(angle),
                         .04*np.sin(angle), .3*winter, .2*vacation, drift*ramps])

    # Robust ridge regression. Isolated sales peaks get little leverage.
    w = np.ones(n)
    penalty = .16 * np.eye(X.shape[1])
    for _ in range(5):
        xw = X[:n].T * w
        fit = X @ np.linalg.solve(xw @ X[:n] + penalty, xw @ z)
        e = z - fit[:n]
        scale = np.clip(1.4*np.median(abs(e)), .2, .55)
        w = 1 / (1 + (e / (2*scale))**4)
    return np.maximum(np.expm1(fit), .1)


def event_weights(y, level, residual, H, regular):
    n = len(y)
    v = np.exp(np.arange(-n, 0) / 120)
    w = np.tile(v, (H, 1))
    high = (y > np.maximum(2*level, .38*np.quantile(y, .95))) & (residual > 1.15)
    first = high & ~np.r_[False, high[:-1]]
    ix = np.flatnonzero(first)
    if len(ix) < 5 or np.quantile(y, .98) <= 2.5*np.median(y):
        return w

    # Smooth the empirical gap distribution. Condition on the time
    # already elapsed and allow another event within the horizon.
    age = n - ix[-1]
    bandwidth = 1 if regular else 2
    d = np.arange(n+H)[:, None] - np.diff(ix)
    mass = np.exp(-.5*(d/bandwidth)**2) @ np.exp((ix[1:]-n)/80)
    mass[:4] = 0
    mass /= mass.sum()
    survival = mass[age:].sum()
    p = mass[age:age+H] / (survival + 1e-8)
    for i in range(1, H):
        p[i] += p[:i] @ mass[i:0:-1]
    p = np.minimum(p, .35)

    # Reweight peak starts, second weeks and ordinary weeks separately.
    second = high & np.r_[False, first[:-1]]
    rate = v[first].sum() / v.sum()
    lag = np.r_[0, p[:-1]]
    remaining = 1 - p - lag * v[second].sum()/v[first].sum()
    w *= (remaining * v.sum()/v[~(first | second)].sum())[:, None]
    w[:, first] = v[first] * (p/rate)[:, None]
    w[:, second] = v[second] * (lag/rate)[:, None]
    confidence = (.84 if regular else .5) * min(1, 4*survival)
    w = confidence*w + (1-confidence)*v

    if first[-1]:
        # Last week was itself a peak start. Look directly at what followed.
        after = ix[:-1] + 1
        f = .7*np.clip(residual[-1]/np.median(residual[ix]), .2, 1)
        w[0] *= 1-f
        w[0, after] += f*v.sum()/len(after)
    return w


def adjust(y, H, m, freq, start, name, b):
    y = np.asarray(y, float)[-5*52:]
    n = len(y)
    if n < 104 or not np.isfinite(y).all() or np.ptp(y) == 0:
        return b
    level = levels(y, H, start)
    center = np.sqrt(level + .5)
    r = np.sqrt(y + .5) - center[:n]
    w = event_weights(y, level[:n], r, H, name.startswith('QTY_B4_'))
    j = r.argsort()
    w = w[:, j]
    cdf = (w.cumsum(1) - .5*w) / w.sum(1, keepdims=True)
    shifts = np.array([np.interp(Q, c, r[j]) for c in cdf]).T
    q = np.maximum(center[n:] + shifts, 0)**2 - .5

    # B1 has recurring year-end peaks. Pool adjacent weeks to allow
    # for the weekday of Christmas and temper exceptional prior years.
    if name.startswith('QTY_B1_'):
        for i in range(H):
            day = (start.timetuple().tm_yday + 7*i) % 365.25
            if 345 <= day <= 363:
                k = n+i - np.arange(52, n-1, 52)
                s = np.r_[r[k-1], r[k], r[k], r[k+1]]
                weight = .65*np.clip(np.median(s), 0, 1)
                holiday = np.maximum(center[n+i] + np.quantile(s, Q), 0)**2 - .5
                q[:, i] += weight*(np.minimum(holiday, level[n+i]*(1+3*Q)) - q[:, i])

    return .75*np.maximum(q, 0) + .25*b


def predict(y, H, m, freq, start, name):
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        q = adjust(y, H, m, freq, start, name, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
