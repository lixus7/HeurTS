import numpy as np
import base

HOUR = 12
DAY = 24 * HOUR
WEEK = 7 * DAY
SHORT = 4 * HOUR
HALF_DAY = DAY // 2
P = np.arange(1, 10) / 10


def quant(x, w):
    # Each column has its own set of historical observations.
    ix = np.argsort(x, axis=0)
    v = np.take_along_axis(x, ix, 0)
    c = np.take_along_axis(w*np.isfinite(x), ix, 0).cumsum(0)
    return np.array([v[(c >= p*c[-1]).argmax(0), np.arange(x.shape[1])] for p in P])


def analog(y, H):
    # Drifting short cycles. Locate the phase by matching a recent window.
    g = np.flatnonzero(np.isfinite(y))
    x = np.interp(np.arange(len(y)), g, y[g])
    z = x.clip(*np.percentile(x[-2*DAY:], [5, 95]))
    view = np.lib.stride_tricks.sliding_window_view
    length = HOUR + HOUR//2
    X = view(z, length)
    dist = np.abs(X[:-H]-X[-1]) @ np.exp(np.arange(-length, 0)/8)
    dist *= 1+np.arange(len(dist))[::-1]/WEEK
    # Interpolation across an outage must not become a matching example.
    missing = np.r_[0, np.cumsum(~np.isfinite(y))]
    span = H + length
    valid = missing[span:] == missing[:-span]
    dist[~valid] = np.inf
    k = min(60, valid.sum())
    if k < HOUR:
        raise ValueError("too few complete windows")
    ix = np.argpartition(dist, k)[:k]
    w = 1/(dist[ix]+np.max(dist[ix])*.15+1e-9)**2
    return quant(view(x,H)[ix+length], w[:,None])


def smooth(x, w):
    # Integrate a band around each quantile so the transition from
    # idle to saturated is less sensitive to a single historical run.
    ix = x.argsort()
    v = x[ix]
    w = w[ix]
    c = w.cumsum(0)
    a = np.vstack((np.zeros(w.shape[1]), (w*v[:,None]).cumsum(0)))

    def integral(u):
        rows = np.array([np.searchsorted(col, u) for col in c.T]).T
        j = np.arange(w.shape[1])
        return a[rows+1,j] + v[rows]*(u[:,None]-c[rows,j])

    radius = .075
    return (integral(P+radius)-integral(P-radius))/(2*radius)


def burst(y, H, top):
    # Smooth in lead time, with finer resolution in the first hours.
    h = np.arange(H)
    step = 3 * HOUR
    knots = np.r_[0, 2, HOUR//2, HOUR, 2*HOUR, step, np.arange(SHORT, H+step, step)]
    u = np.unique(np.minimum(H-1, knots))
    g = np.flatnonzero(np.isfinite(y))
    x = y[g]
    t = (len(y)-g)[:,None]

    def norm(w):
        return w/w.sum(0)

    lag = t+u
    day = (lag + HALF_DAY) % DAY - HALF_DAY
    week = (lag + WEEK//2) % WEEK - WEEK//2
    level = x[-2*DAY:].mean()/x.mean()
    memory = (2*WEEK)*np.minimum(1, .2+level+u/(3*DAY))
    prior = norm(np.exp(-t/memory-.5*(day/step)**2)*(1+np.exp(-.5*(week/HALF_DAY)**2)))
    local = norm(np.exp(-t/(1+u/2)))

    # Similar histories over several timescales
    z = np.interp(np.arange(len(y)), g, x)/top
    c = np.r_[0,z.cumsum()]
    dist = np.zeros(len(y))
    for k in (1, HOUR//2, 2*HOUR, 6*HOUR):
        avg = (c[k:]-c[:-k])/k
        dist[k-1:] += np.abs(avg-avg[-1])
    dist[~np.isfinite(y)] = np.inf
    dist[:6*HOUR] = np.inf
    r = np.searchsorted(u, HALF_DAY, side="right")
    ix = g[:,None]-1-u[:r]
    d = dist[ix]
    d[ix < 0] = np.inf
    near = norm(np.exp(-d/(.1+.4*np.partition(dist,HALF_DAY)[HALF_DAY])-t/(2*WEEK)))
    local[:,:r] += .3*(near-local[:,:r])

    # A just-started job can already be at capacity.
    hot = np.clip((np.min(z[-2:])-.8)/.2,0,1)
    local += .7*hot*(norm(np.exp(-t/2))-local)
    f = np.exp(-(1+u)/(8*HOUR))
    q = smooth(x, local*f+prior*(1-f))
    return np.array([np.interp(h,u,v) for v in q])


def forecast(y, H, start, b):
    x = y[np.isfinite(y)]
    if len(x)<2*DAY or not np.isfinite(y[-HOUR:]).all():
        return b

    def d(k, z=y):
        v = abs(z[k:]-z[:-k])
        v = v[np.isfinite(v)]
        return v.mean() if len(v) else np.inf

    # Compare to two lags away from hourly and half-hourly pulses.
    e = (d(137) + d(181)) / 2
    if not np.isfinite(e):
        return b
    top = np.quantile(x,.99)
    if top>5*np.median(x) and d(1)<.4*e and d(DAY)>.75*e:
        # A flat intermediate step after saturation can be the job
        # winding down. Leave that regime to the baseline.
        recent = y[-6:]/top
        if np.ptp(x[-2*DAY:]) == 0 or (
            .05 < recent.mean() < .9 and np.ptp(recent)<.05
            and np.max(x[-SHORT:])>.9*top):
            return b
        # When quiet, retain the baseline's short-term restart risk.
        quiet = np.max(y[-2*HOUR:]) < .05*top
        if quiet and H <= SHORT:
            return b
        q = (.7*burst(y, H, top)+.3*b).clip(x.min(),x.max())
        # Limit upward adjustments in proportion to recent activity.
        q = np.minimum(q, b + top*x[-2*DAY:].mean()/x.mean())
        if quiet:
            w = np.clip(np.arange(H)/SHORT-1,0,1)
            q = b + w*(q-b)
        return q
    z = y[-5*DAY:]
    h = np.arange(H)

    # Scheduled daily jobs, with weekday/weekend differences.
    if d(DAY)<.7*min(e,d(HOUR)):
        if H<DAY or len(x)<WEEK:
            return b
        days = np.arange(1,len(y)//DAY+1)[:,None]
        # Treat 22:00 (the initial timestamp) as the day boundary.
        stamp = (start.hour+2)*HOUR + start.minute//5
        dow = start.weekday()+(stamp+h)//DAY
        same = (dow%7>=5)==((dow-days-h//DAY)%7>=5)
        w = np.exp(-days/5)*np.where(same,1,.15)
        p = quant(y[h%DAY-days*DAY],w)
        return np.where(np.isfinite(p), .7*p+.3*b, b)

    q = b.copy()
    v = d(HOUR,z)
    ref = (d(HOUR-1,z)+d(HOUR+1,z))/2
    a = y[-2*DAY:].reshape(-1,HOUR)
    weights = np.exp(np.arange(-len(a),0)[:,None]/12)
    typical = np.nanmedian(a)
    if v < .85*min(ref,d(3,z)) and typical>0 and v<.15*typical:
        # An hourly pulse on a background level that can change in steps.
        p = quant(a, weights)
        res = a-p[4]
        shift = .7*np.median(res[-1])+.3*np.nanmedian(res[-6:])
        pulse = p[:,h%HOUR]+shift
        # If the level already dropped at the weekend, allow for
        # a return towards the previous workday on Monday morning.
        since = (start.weekday()-5)%7*DAY+start.hour*HOUR+start.minute//5
        if HOUR <= since < 2*DAY + 9*HOUR and since+DAY <= len(y):
            before = y[-since-DAY:-since]
            after = y[-since:]
            before = before[np.isfinite(before)]
            baselevel = np.median(before) if len(before) >= DAY//2 else 0
            if np.nanmedian(after) < baselevel-v:
                f = np.clip((since+h-2*DAY-8*HOUR)/(2*HOUR),0,1)
                pulse += f*(baselevel-np.median(pulse[4]))
        q = .3*b+.7*pulse
    elif d(1,z) > .8*d(137,z) and min(d(2,z),d(3,z),d(6,z),v)<.8*d(1,z):
        u = min(8*HOUR, H)
        r = analog(y,u)
        f = .85*np.exp(-h[:u]/(8*HOUR))
        q[:,:u] += f*(r-b[:,:u])

    # Preserve the mass at zero outside the usual active slots.
    if typical == 0:
        p = quant(a, weights)[:,h%HOUR]
        q = np.where(p==0,0,q)
        if v<.85*ref:
            active = (a > 0).sum(0) / np.isfinite(a).sum(0)
            q = np.where(active[h%HOUR] > .7, .7*p+.3*q, q)
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all="ignore"):
            q = forecast(np.asarray(y, float), H, start, b)
        if q.shape==b.shape and np.isfinite(q).all():
            return np.sort(np.maximum(q,0),axis=0)
    except Exception:
        pass
    return b
