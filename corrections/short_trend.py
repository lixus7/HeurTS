"""Short histories: marginalize over trend, measurement error and seasonality."""
import numpy as np
from scipy.special import ndtri

TREND = True
MONTH = True
MOMENTUM = True
START = True
MOTION = True
PEAK = True
DAYLIGHT = True

_PROB = np.arange(1, 10) / 10
_NORMAL = ndtri(_PROB[:, None])


def _unit(x):
    return np.clip(x, 0., 1.)


def _factor(k):
    """Batched Toeplitz Cholesky, Schur recurrence, O(n²) per candidate."""
    b, n = k.shape
    # Store columns contiguously. Each reflection removes one innovation.
    cols = np.zeros((b, n, n))
    a = k / np.sqrt(k[:, :1])
    cols[:, 0] = a
    v = a[:, 1:]
    for i in range(1, n):
        a = a[:, :-1]
        r = v[:, :1] / a[:, :1]
        scale = 1 / np.sqrt(1 - r*r)
        a, v = (a - r*v)*scale, ((v - r*a)*scale)[:, 1:]
        cols[:, i, i:] = a
    return cols.transpose(0, 2, 1)


def _model(x, horizon, m, positive):
    n = len(x) - 1
    j = np.arange(n + horizon + 1)
    walk = (j == 0).astype(float)
    noise = 2*walk - (j == 1)
    # A drift variance of .5 gives a random walk two zero-drift pseudo-steps.
    # Unit random walk. Observation SD 0.1, 1 or 10 times the walk SD.
    # No momentum, or velocity correlated over 2 or 8 steps, scaled
    # so its innovation variance stays comparable. Drift optional.
    k = np.array([a*noise + walk + b*np.exp(-j/t) + c
                  for a in (.01, 1., 100.)
                  for b, t in ((0, 1), (2, 2), (8, 8))
                  for c in (0, .5)])
    if m > 1:
        # Slowly evolving phase effects, in differences. A 16-cycle memory
        # keeps most of last year's signal. SD tiers spaced by factors of 4.
        u = (j % m == 0)*np.exp(-j/(m*16))
        season = 2*u - u[np.abs(j-1)] - u[np.minimum(j+1, j[-1])]
        tiers = np.array([0., .5, 8., 128.])
        k = (k[:, None] + k[:, 0, None, None]*tiers[:, None]*season).reshape(-1, len(j))

    X = x[:, None]
    jac = np.zeros_like(X[1:])
    if positive:
        # Offset from the initial prefix only. Prevent a zero dominating log growth.
        offset = max(.05*x[:n//2+1].mean(), 1e-12)
        a = x + offset
        X = np.column_stack((x, 2*np.sqrt(a), np.log(a)))
        jac = -np.log(a[1:, None])*np.array([0., .5, 1.])

    # Whitening yields prefix likelihoods and all rolling forecasts in one pass.
    L = _factor(k[:, :-1])
    e = np.broadcast_to(np.diff(X, axis=0), (len(k), n, X.shape[1])).copy()
    for i in range(n):
        e[:, i] -= np.einsum('bn,bnx->bx', L[:, i, :i], e[:, :i])
        e[:, i] /= L[:, i, i, None]
    det = np.log(np.diagonal(L, axis1=1, axis2=2)[:, :n]).cumsum(1)
    ss = (e**2).cumsum(1)
    jac = jac.cumsum(0)

    def predict(t, h, z):
        var = ss[:, t-1]/t
        ll = jac[t-1] - .5*t*np.log(var.clip(min=1e-20)) - det[:, t-1, None]
        # Temper likelihood to avoid one regime or outlier choosing the model.
        w = np.exp(.5*(ll-ll.max()))
        w /= w.sum()
        A = L[:, t:t+h, :t+h].cumsum(1)
        mu = X[t, :, None] + np.einsum('bni,bhn->bih', e[:, :t], A[:, :, :t])
        sd2 = np.sum(A[:, :, t:]**2, axis=2)
        scale = np.sqrt(var[:, :, None]*sd2[:, None, :])
        P = mu[:, :, None, :] + z*scale[:, :, None, :]
        if positive:
            P[:, 1] = (P[:, 1].clip(min=0)/2)**2 - offset
            # Cap explosive compound growth at two doublings.
            P[:, 2] = np.exp(np.minimum(P[:, 2], np.log(x[:t+1].max()*4+1e-16))) - offset
            P = P.clip(min=0)
        return np.einsum('bi,bikh->kh', w, P)

    # Baseline gives equal votes to persistence and a three-point noise
    # smoother. With a known cycle, add half seasonal persistence.
    # At most five cuts in the second half, reserving three test spans.
    h = min(horizon, max(1, n//6))
    cv = []
    for t in np.unique(np.linspace(n//2, n-h, 5, dtype=int)):
        pred = predict(t, h, 0)[0]
        ref = .5*(x[t] + x[t-2:t+1].mean())
        if 1 < m <= t:
            ref = (ref + x[t+1-m+np.arange(h) % m])/2
        truth = x[t+1:t+1+h]
        cv.append([np.mean(abs(truth-p)) for p in (pred, ref)])
    a, b = np.mean(cv, axis=0)
    return predict(n, horizon, _NORMAL), (b-a)/(b+a+1e-12)


def _low(y, q, m, monthly, positive):
    # Eight observations allow a 3-point reference and several holdouts.
    # Use eight years of monthly history at most. Fade beyond 2 years
    # of monthly forecasts, and discount short-history prior for long series.
    x = y[-96:]
    if len(x) < 8 or not np.isfinite(x).all() or np.ptp(x) == 0:
        return q
    s = x.std()
    if not s > 0 or not np.isfinite(s):
        return q
    loc = 0. if positive else x.mean()
    h = min(q.shape[1], 32)
    r = q[:, :h]
    width = r[-1] - r[0]
    fade = _unit((32-np.arange(h))/8)
    out = q.copy()
    # Full prior influence up to 64 observations (two 32-step spans).
    # For the noisier tails take half the center weight, with a tighter cap.
    if TREND:
        p, cv = _model((x-loc)/s, h, m, positive)
        p = p*s + loc
        # The rolling benchmark is a proxy. Keep at least a quarter of q.
        w = np.clip(.5+.5*cv, .25, .75)*min(1, 64/len(y))*fade
        shift = np.clip(p[4]-r[4], -2*width, 2*width)
        dev = np.clip((p-p[4])-(r-r[4]), -width, width)
        out[:, :h] += w*(shift + .5*dev)
    if MONTH and monthly and positive:
        # Small pooled bias correction. Reduce as 1/sqrt(years) after 12 cycles.
        out[:, :h] += .05*width*min(1, 12*m/len(y))**.5*fade
    return out


def _speed(v, h, tau, start=3, required=6):
    # Triangular smoothing over three increments. Test damped extrapolation
    # against persistence, giving full weight at 25% MAE savings.
    z = np.diff(v)
    rate = (3*z[2:] + 2*z[1:-1] + z[:-2])/6
    t = np.arange(start, len(v)-h)
    steps = np.arange(1, h+1)
    r = v[t[:, None]+steps] - v[t, None]
    u = rate[t-3]
    ok = np.all(np.isfinite(r), axis=1) & np.isfinite(u)
    if ok.sum() < required:
        return 0., 0.
    target = tau*(1-np.exp(-steps/tau))*u[ok, None]
    skill = 1 - np.mean(abs(r[ok]-target))/(np.mean(abs(r[ok]))+1e-10)
    return rate[-1], _unit(4*skill)


def _momentum(y, q, h, positive):
    # Daily/weekly: a few steps of growth, recency limited to 512 origins.
    if len(y) < 20 or not np.isfinite(y[-8:]).all():
        return q
    x = y[-512:]
    s = np.nanstd(x)
    if not s > 0:
        return q
    # Small floor for sparse values. Five-step damping and one extra
    # validation step cover roughly a working week. Fade after step two.
    off = .1*s
    z = np.log(x+off) if positive else (x-x[-1])/s
    rate, w = _speed(z, min(len(h), 6), 5, start=4, required=12)
    if w <= 0:
        return q
    pred = z[-1] + rate*5*(1-np.exp(-h/5))
    val = np.exp(np.minimum(pred, np.log(np.nanmax(y)*5)))-off if positive else pred*s+x[-1]
    width = q[-1]-q[0]
    delta = np.clip(val-q[4], -width, width)
    return q + w*_unit((7-h)/5)*np.where(delta*rate > 0, delta, 0.)


def _start(y, q, h):
    # Hurdle model: two blocks of at most 14, with >=3 older blocks.
    x = y[-168:]
    if len(x) < 32 or not np.isfinite(x).all() or np.ptp(x) == 0:
        return q
    v = x-x.min()
    active = v > 1e-6*v.max()
    # 168 gives up to twelve fortnight blocks. Use at least six points
    # per recent block. Require substantial old inactivity (>=40%).
    n = min(14, len(x)//5)
    old = active[:-2*n].mean()
    now = active[-n:].mean()
    if old >= .6 or now <= old:
        return q
    prev = active[-2*n:-n].mean()
    # Recent block counts twice, two historical pseudo-observations.
    p = (2*n*now+n*prev+2*old)/(3*n+2)
    p = _unit(p+.25*(now-prev))
    r = (_PROB-1+p)/p
    f = v[active][-2*n:]
    target = np.where(r < 0, 0, np.quantile(f, _unit(r))) + x.min()
    # Trust a quarter of the rise in activity rate. Retain >=20% of q,
    # with full correction only after a rise by a third or more.
    w = .8*min(1, (.6-old)*3, (now-old)*3)*np.minimum(1, n/h)
    return q + w*(target[:, None]-q)


def _motion(y, q, h, m):
    # Average four scales, a half to a sixteenth of a cycle. Only extend
    # momentum when between-cycle SD is substantial. Limit to eight weeks.
    if m < 8 or len(y) < 7*m:
        return q
    s, loc = y.std(), y.mean()
    if not s > 0:
        return q
    x = (y[-min(len(y)//m, 56)*m:]-loc)/s
    if x.reshape(-1, m).mean(1).std() < .65:
        return q
    # Damping time four blocks, check through one extra block. Fade the
    # adjustment over the second damping time and cap at half a band.
    shifts = []
    for k in np.unique(np.maximum(1, np.rint(m/np.array([2, 4, 8, 16])).astype(int))):
        v = x[-(len(x)//k)*k:].reshape(-1, k).mean(1)
        rate, w = _speed(v, 5, 4)
        t = (h-.5)/k+.5
        p = v[-1]+rate*4*(1-np.exp(-t/4))
        delta = p*s+loc-q[4]
        shifts.append(w*np.where(delta*rate > 0, delta, 0.)*_unit(2-t/4))
    width = (q[-1]-q[0])/2
    return q + np.clip(np.mean(shifts, axis=0), -width, width)


def _peak(y, q, h, m):
    # At least hourly resolution. Strong common off-hours and a single
    # active arc, allowing a small amount of background noise.
    d = len(y)/m
    if not 2 <= d < 16:
        return q
    floor, peak = y.min(), np.ptp(y)
    x = (y-floor)/peak
    t = np.arange(-len(y), 0) % m
    z = np.zeros(m)
    np.maximum.at(z, t, x)
    active = z > .005
    dark = np.mean(z < .001)
    if dark < .25 or active.mean() < .12 or np.mean(x < .001) < .3:
        return q
    ph = np.exp(2j*np.pi*np.arange(m)/m)
    center = np.angle(active @ ph)
    dist = abs(np.angle(ph*np.exp(-1j*center)))
    shape = np.maximum(0., np.cos(np.minimum(np.pi*.5, dist/(2*active.mean()))))**1.5
    reg = np.corrcoef(shape, z)[0, 1]
    peaks = x[-int(d)*m:].reshape(-1, m).max(1)
    repeat = _unit((peaks.mean()-.5)*4)
    # Correlation from moderate to strong and 6-10 quiet hours. Give
    # full trust only if typical peaks reach 75% of the maximum.
    w = _unit((reg-.4)*3)*_unit((dark-.25)*6)*min(1, 7/d)*repeat
    w *= _unit((16-d)/2)  # retire the short sample prior after two weeks
    if not w > 0:
        return q
    # Quarter of observed fitted height, rest a cloudy-day prior (1/6
    # of maximum, doubled with just two days); spread from near off to sunny.
    a = shape[t]
    amp = .25*(x@a)/(a@a) + .125*(1+2/d)
    f = shape[np.arange(len(h)) % m]*amp*peak
    weight = w*.5*_unit(h/(m/4))
    return q + weight*(floor + f*np.linspace(.1, 1.9, 9)[:, None] - q)


def _daylight(y, q, h, m):
    # 3-5 weekly samples to estimate a local change in active duration.
    weeks = min(len(y)//(7*m), 5)
    if weeks < 3:
        return q
    z = y[-min(len(y)//m, 35)*m:].reshape(-1, m)
    floor, s = z.min(), np.ptp(z)
    if not s > 0:
        return q
    active = z > floor+.001*s
    if (active.mean(0) == 0).mean() < .25 or active.mean() < .2:
        return q
    ph = np.exp(2j*np.pi*np.arange(m)/m)
    center = np.angle(active.mean(0) @ ph)
    dist = np.angle(ph*np.exp(-1j*center))*m/(2*np.pi)
    if active[:, abs(dist) > m*.35].mean() > .01:
        return q
    weekly = active.sum(1)[-weeks*7:].reshape(-1, 7).mean(1)
    t = np.arange(weeks)-(weeks-1)/2
    slope = (weekly@t)/(t@t)
    fit = weekly.mean()+t*slope
    err = np.std(fit-weekly)
    # Quarter-bin allowance for rounding. Require >=15 min change per week.
    strength = _unit(abs(slope)/(err+.25)-.5)*_unit((abs(slope)*24/m-.25)*8)
    if strength <= 0:
        return q
    length = fit[-1]+slope*np.minimum(.5+(h-.5)/(7*m), 2)
    length = np.clip(length, .8*weekly[-1], 1.2*weekly[-1])
    n = m*(len(h)//m)
    ref = (q[4, :n] > floor+.001*s).mean()*m if n else fit[-1]
    if ref <= 0:
        return q
    # Limit the forecast to two weeks of drift and 20% change, the
    # correction itself to 15%. Height scales roughly as duration squared.
    r = np.clip(length/ref, .85, 1.15)
    i = np.arange(len(h))
    j = i+dist[i % m]*(1/r-1)
    p = np.stack([np.interp(j, i, row) for row in q])
    return q + .75*strength*((p-floor)*r**2+floor-q)


def adjust(y, q, H, m, freq):
    y, q = np.asarray(y, float), np.asarray(q, float)
    good = np.isfinite(y)
    if not np.isfinite(q).all():
        fill = y[good][-1] if good.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, fill), axis=0)
    if H < 1 or good.sum() < 8:
        return q
    values = y[good]
    if values.min() == values.max():
        return q
    positive = values.min() >= 0
    unit = str(freq).upper().split('-')[0]
    h = np.arange(1, H+1)
    out = q
    with np.errstate(all='ignore'):
        if unit in ('M', 'Q', 'A', 'Y'):
            out = _low(y, q, m, unit == 'M', positive)
        elif unit in ('D', 'W'):
            if START:
                out = _start(y, out, h)
            if MOMENTUM:
                out = _momentum(y, out, h, positive)
        elif unit.endswith(('H', 'T', 'S')) and good.all():
            if PEAK and m >= 24:
                out = _peak(y, out, h, m)
            if DAYLIGHT and m >= 24:
                out = _daylight(y, out, h, m)
            if MOTION:
                out = _motion(y, out, h, m)
    if out is q or not np.isfinite(out).all():
        return q
    if positive:
        out = np.maximum(0., out)
    return np.maximum.accumulate(out, axis=0)
