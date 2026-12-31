import datetime as dt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import base

Q = np.arange(1, 10)/10
LEADS = [1, 2, 3, 5, 8, 12, 18, 24, 36, 48, 72, 96, 120, 144]


def avg(x, k):
    a = np.cumsum(np.pad(x, (k, 0), 'edge'))
    return (a[k:] - a[:-k])/k


def wq(x, w):
    j = np.argsort(x)
    c = w[j].cumsum()
    return np.interp(c[-1]*Q, c, x[j])


def curve(h, l, z):
    return np.array([np.interp(h, l, v) for v in np.array(z).T])


def match(x, h, wind):
    # Distance between recent histories. Report degrees on the original scale.
    if wind:
        y = np.exp(1j*np.deg2rad(x))
        d = 0
        for k in (1, 4, 18, 72):
            u = avg(y, k)
            d += abs(u-u[-1])**2
    else:
        y = (x > 0)*1.
        if not y[-18:].any():
            return np.zeros((9, len(h)))
        d = 3*(y-y[-1])**2
        for k in (4, 18):
            u = avg(y, k)
            d += (u-u[-1])**2
        v = np.minimum(x/np.median(x[x > 0]), 2)
        d += .5*(v-v[-1])**2
    w = np.exp(-d/(.02+np.partition(d, 80)[80]))
    l = LEADS + [216, 288]
    z = []
    for a in l:
        r = np.exp(-a/180)
        v = w[:-a]
        z.append(wq(x[a:], v*r+(1-r)*v.mean()))
    return curve(h, l, z)


def solar(y, h, start):
    n = len(y)
    # Fixed UTC+1. Each timestamp closes its ten-minute interval.
    s = base._A._sunlight(start-dt.timedelta(hours=1), 600,
                          np.arange(-n-4, len(h)+2), 50.91, 11.57)
    g = s[3:-3]
    f = g+.015*np.exp(-g/.025)*np.clip((s[:-6]+s[6:])/.04, 0, 1)
    x = y/np.maximum(f[:n], .01)
    e = g[:n]
    valid = e > 0
    grid = np.linspace(0, 1, 13)**1.6
    rec = np.exp(np.arange(-n, 0)/5000)
    z = [wq(x[valid], (rec*np.exp(-((e-a)/(.04+.35*a))**2))[valid])
         for a in grid]
    q = curve(g[n:], grid, z)
    # During daylight, condition on transmission in the last two hours.
    if valid[-1]:
        u = np.clip(x/max(q[4, 0], 1), 0, 3)
        d = .2*((e-e[-1])/(.08+e[-1]))**2
        for k in (1, 4, 12):
            v = avg(u, k)
            d += (v-v[-1])**2
        d[~valid] = 100
        w = np.exp(-d/(.02+np.partition(d, 60)[60]))
        order = np.argsort(x)
        for j in h[:60]:
            a = g[n+j-1]
            if a <= 0:
                break
            i = order[order >= j]
            b = w[i-j]*valid[i]*np.exp(-((e[i]-a)/(.06+.5*a))**2)
            c = b.cumsum()
            p = c[-1]/(c[-1]+2+j/4)
            q[:, j-1] += p*(np.interp(c[-1]*Q, c, x[i])-q[:, j-1])
    return q*f[n:]


def model(x, h, start, name):
    t = np.arange(-len(x), len(h))
    c = base.CARD[name]
    vap = ('vapour' in name and 'deficit' not in name) or 'specific' in name
    bar = 'air pressure' in name
    rh = 'relative' in name
    fast = any(k in name for k in ('wind', 'carbon', 'relative', 'deficit'))
    if vap:
        # Log vapour pressure is close to linear in temperature or dew point.
        c = base.CARD['air temperature (degC)' if 'saturation' in name
                      else 'dew point (degC)']
        x = 15*np.log(x)
    a = base._A._season(c['months'], start.timetuple().tm_yday+t/144)
    ratio = c['scale'] == 'ratio'
    x = x*np.exp(-a[:len(x)]) if ratio else x-a[:len(x)]
    low = x.min()
    if fast and not rh:
        x = np.sqrt(x-low)

    # Daily profile aligned to the forecast origin.
    G = len(x)//144
    z = x[-G*144:].reshape(-1, 144)
    weights = np.exp(np.arange(-G, 0)/(28 if bar else 16))
    mu = gaussian_filter1d(np.average(z, axis=0, weights=weights), 5, mode='wrap')
    v = x-mu[t[:len(x)] % 144]
    sd = v.std()
    v = v/sd
    X = np.array([v]+[v-avg(v, k) for k in (3, 9, 24, 72, 144)]).T
    X = X/np.maximum(X.std(0), .03)
    angle = (t[:len(x)]+1)*2*np.pi/144
    if not bar:
        vol = avg(abs(v-avg(v, 4)), 12)
        s = vol/vol.mean()
        X = np.column_stack([X, .4*(s-1), .4*(s-1)*X[:, 0]])

    # Direct ridge forecasts of changes, with time-of-day residual quantiles.
    strength = min(1., 1.5*mu.std()/sd)
    phase = np.exp(2.5*strength*np.cos(angle))
    weights = phase/phase.mean() + .15
    out = []
    for j in LEADS:
        F = X[:-j:3]
        b = v[j::3]-v[:-j:3]
        W = (F*weights[:-j:3, None]).T
        p = np.linalg.solve(W@F+len(F)*.12*np.eye(X.shape[1]), W@b)
        w = np.exp((1+strength)*np.cos(angle[:-j:3]))
        if not bar:
            w *= np.exp(-abs(s[:-j:3]-s[-1])/(1+j/12))
        out.append(v[-1]+X[-1]@p+wq(b-F@p, w))
        if j >= len(h):
            break
    q = curve(h, LEADS[:len(out)], out)

    if len(h) > 60:
        clim = np.quantile(v, Q)[:, None]
        if fast:
            T = v[-G*144:].reshape(G, 24, 6)
            u = np.quantile(np.stack([np.roll(T, r, 1) for r in range(-2, 3)]),
                            Q, axis=(0, 1, 3))
            clim = .3*clim+.7*curve(((h-3.5)/6) % 24, np.arange(25),
                                    np.c_[u, u[:, 0]].T)
        # Shrink noisy lag-one-day correlations towards a class timescale.
        decay = 500 if bar else 90 if fast else 250
        rho = np.corrcoef(v[144:], v[:-144])[0, 1]
        rho = .7*np.exp(-144/decay)+.3*np.clip(rho, 0, 1)
        r = rho**(h/144)
        long = v[-1]*r+clim*np.sqrt(1-r**2)
        q += (long-q)*np.clip((h-60)/96, 0, 1)
    q = q*sd+mu[(h-1) % 144]
    if fast and not rh:
        q = low+np.maximum(q, 0)**2
    q = q*np.exp(a[len(x):]) if ratio else q+a[len(x):]
    return np.exp(q/15) if vap else q


def adjust(y, H, start, name, b):
    h = np.arange(1, H+1)
    valid = np.where(np.isfinite(y) & (y > -999))[0]
    if len(valid) < 720 or not np.ptp(y[valid]):
        return b
    x = np.interp(np.arange(len(y)), valid, y[valid])
    if 'rain' in name:
        return match(x, h, False)
    if 'direction' in name:
        return np.clip(.6*match(x, h, True)+.4*b, 0, 360)
    if 'radiation' in name:
        q = solar(x, h, start)
        return np.maximum(.75*q+.25*b, 0)
    q = model(x, h, start, name)
    weight = .55
    if 'wind' not in name and 'air pressure' not in name:
        # Less support for extrapolating daytime heating after sunset.
        sun = base._A._sunlight(start-dt.timedelta(hours=1), 600, h-2, 50.91, 11.57)
        weight *= np.clip(np.maximum(h/96, sun/.13), 0, 1)
    q = weight*q+(1-weight)*b
    if 'relative' in name:
        return np.clip(q, 0, 100)
    if any(k in name for k in ('wind', 'vapour', 'specific')):
        return np.maximum(q, 0)
    return q


def predict(y, H, m, freq, start, name):
    # Rain uses only empirical transitions unless the history is inadequate.
    b = None if 'rain' in name else base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            q = adjust(np.asarray(y, float), H, start, name, b)
        if q is not None and q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b if b is not None else base.base(y, H, m, freq, start, name)
