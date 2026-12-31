"""48-step hourly quantiles. Infer the cycle from the observations."""
import numpy as np
from scipy.special import ndtri
import base

Z = ndtri(np.arange(1, 10)/10)[:, None]


def smooth(y, H, p):
    # Same-phase increments, measured in ticks. Pool neighbouring phases.
    d = np.rint((y[p:] - y[:-p])*10)
    a = d[-(len(d)//p)*p:].reshape(-1, p).mean(0)
    h = np.arange(p)
    dist = abs(h[:, None]-h)
    weights = np.exp(-.5*(np.minimum(dist, p-dist)/2)**2)
    drift = d.mean() + .5*(weights @ (a-a.mean()))/weights.sum(1)
    r = d - drift[np.arange(-len(d), 0) % p]

    # Taper empirical autocovariance and allow uncertainty in local drift.
    n = 96
    l = np.arange(n+H)
    c = np.correlate(r, r, 'full')[len(r)-1:len(r)-1+len(l)]/len(r)
    c *= np.exp(-.5*(l/60)**2)
    c += .2*c[0]
    K = c[abs(l[:, None]-l)]
    # Accumulate all increments since the last observation at each phase.
    i = np.arange(H)
    B = np.tril((i[:, None]-i) % p == 0).astype(float)
    C = B @ K[n:, :n]
    W = np.linalg.solve(K[:n, :n], C.T).T
    v = np.diag(B @ K[n:, n:] @ B.T - W @ C.T)
    mu = np.rint(10*y[-p+i%p]) + B @ drift[i%p] + W @ r[-n:]
    return np.rint(mu + Z*np.sqrt(np.maximum(v, 0)))/10


def load(x, b):
    # Locate the two consecutive days with the weakest morning ramp.
    x = np.log(x)
    n = len(x)
    ramp = x[:, 8:11].mean(1)-x[:, 2:4].mean(1)
    prof = np.array([np.median(ramp[j::7]) for j in range(7)])
    weekend = np.argmin(prof+np.roll(prof, -1))
    phase = (np.arange(n+2)-weekend) % 7
    kind = np.minimum(phase, 3)
    # Separate the return to work from ordinary working days.
    curves = x[1:] - x[:-1, -1:]
    q = b.copy()
    for i in range(2):
        if kind[n+i] < 2 or (i and kind[n+i] != 2):
            continue
        use = kind[1:n] == kind[n+i]
        sl = slice(24*i, 24*(i+1))
        prev = x[-1, -1] if not i else np.log(q[4, 23])
        weights = np.exp(np.arange(1-n, 0)/7)*use
        if kind[n+i] == 2:
            # First workday has a characteristic rebound.
            taper = np.exp(-np.arange(24)/48)
        else:
            # Similar closing levels give a better guide to overnight demand.
            z = x[:-1, -1]
            weights *= np.exp(-abs(z-prev)/max(z.std(), 1e-9))
            taper = np.exp(-np.arange(24)/8)
        weights /= weights.sum()
        path = weights @ curves
        if kind[n+i] == 3:
            sd = np.sqrt(weights @ ((curves-path)**2))
            scale = np.log(b[-1, sl]/b[0, sl])/(2*Z[-1])
            ratio = np.clip(sd/np.maximum(scale, 1e-9), .4, 1.5)
            q[:, sl] += taper*(ratio-1)*(b[:, sl]-b[4, sl])
        delta = prev + path - np.log(b[4, sl])
        q[:, sl] *= np.exp(.65*taper*delta)
    return q


def traffic(x, b):
    # Give other days partial weight if their profiles resemble this weekday.
    x = np.sqrt(x)
    idx = np.argsort(x, axis=0)
    v = np.take_along_axis(x, idx, 0)
    h = np.arange(24)
    K = np.exp(-abs(h[:, None]-h)/2)
    K /= K.sum(0)
    pred = []
    for i in range(2):
        z = x[-7+i::-7]
        m = np.median(z, axis=0)
        s = np.median(abs(z-m), axis=0)
        err = np.minimum(abs(x-m)/(.5*(s+s.mean())+1e-6), 5)
        w = np.exp(-.5*(err @ K + err.mean(1)[:, None]))
        w[-7+i::-7] = 1
        w *= np.exp(np.arange(-len(x), 0)[:, None]/28)
        cdf = np.take_along_axis(w, idx, 0).cumsum(0)/w.sum(0)
        # Trim both tails to limit outages and spikes.
        cdf = np.clip((cdf-.15)/.7, 0, 1)
        pred.append((v*np.diff(cdf, axis=0, prepend=0)).sum(0)**2)
    return np.maximum(0, b + .7*(np.ravel(pred)-b[4]))


def predict(y, H, m, freq, start, name):
    b = None
    try:
        y = np.asarray(y, float)
        if H == 48 and len(y) >= 14*24 and np.isfinite(y).all():
            x = y[-24*(len(y)//24):].reshape(-1, 24)
            dy = np.mean(abs(np.diff(y)))
            q = None
            if np.mean(y != np.rint(y)) > .5:
                # The smooth decimal series have a 0.1 grid and two possible periods.
                err = [np.mean(abs(y[j:]-y[:-j])) for j in (23, 24)]
                if min(err) < .4*dy and np.max(abs(y*10-np.rint(y*10))) < .001:
                    q = smooth(y, H, 23+np.argmin(err))
            else:
                b = base.base(y, H, m, freq, start, name)
                if np.mean(abs(np.diff(y, n=2))) < .4*dy and y.min() > 0 and b.min() > 0:
                    q = load(x, b)
                elif len(x)+2 >= 5*7 and y.min() >= 0:
                    q = traffic(x, b)
            if q is not None and q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return b if b is not None else base.base(y, H, m, freq, start, name)
