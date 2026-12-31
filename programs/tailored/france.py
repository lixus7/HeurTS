"""Daily mean diesel price by French department: four small repairs on top of base. Everything is computed from the history that arrives, and base is returned on failure.
1 Sunday: fewer and different stations report, so the mean is low everywhere, and base learns this slowly. Use the gap of the last Sundays of the series.
2 Last day: some departments are noisy from day to day (the reporting stations rotate). The noisier, the less the last day counts.
3 Range: scale it by the changes of the last five weeks, so that the steep rise in July does not keep the later days wide.
4 11 November is a holiday, and the reporting stations resemble a Sunday. Add half of the Sunday gap."""
import datetime as dt
import numpy as np
import base as B


def sunday_gap(y, off, W=6, half=2., k0=.25):
    """off: how many steps after the first one is a Sunday. Returns the gap between a Sunday and the two days on each side, with more weight on recent weeks and shrunk towards 0."""
    n = len(y); e = []; w = []
    for j in range(1, W+1):
        i = n+off-7*j
        if i+2 >= n or i < 2: continue
        e.append(y[i]-np.mean([y[i-2], y[i-1], y[i+1], y[i+2]])); w.append(.5**((j-1)/half))
    return float(np.dot(w, e)/(np.sum(w)+k0)) if e else 0.


def noise_share(y, sun, V=42):
    """First negative autocorrelation of the daily differences: 1 is pure noise, 0 is a random walk. Sundays are removed first."""
    n = len(y); i = np.arange(max(0, n-V), n); k = i[~sun[i]]
    d = np.diff(np.interp(i, k, y[k])); d = d-d.mean()
    return float(np.clip(-2*(d[1:]*d[:-1]).mean()/((d*d).mean()+1e-12), 0, 1))


def _adjust(y, H, start, q):
    n = len(y); g = np.isfinite(y)
    if n < 42 or g[-14:].sum() < 10: return q
    y = np.interp(np.arange(n), np.flatnonzero(g), y[g])
    wd = lambda i: (start+dt.timedelta(days=int(i))).weekday()
    sun = np.array([wd(i-n) == 6 for i in range(n)]); off = next(h for h in range(7) if wd(h) == 6)
    gap = sunday_gap(y, off); x = y.copy(); x[sun & (np.arange(n) >= n-28)] -= min(gap, 0.)
    med = q[4].copy(); dev = q-med; new = med.copy()
    z = x[-1]-x[-4:-1].mean(); new -= .5*noise_share(y, sun)*z
    for h in range(H):
        if wd(h) == 6 and h == 0: new[h] = .25*med[h]+.75*(x[-3:].mean()+gap)
        d = (start+dt.timedelta(days=h)).date()
        if (d.month, d.day) == (11, 11) and wd(h) < 5: new[h] += .5*min(gap, 0.)
    r = y[-35:]
    for h in range(1, H):
        c = r[h+1:]-r[:-h-1]; w = 2.56*np.sqrt((c*c).mean()); s = w/max(q[8, h]-q[0, h], 1e-9)
        dev[:, h] *= np.clip(s, .4, 1.3)**.5
    return np.sort(new+dev, 0)


def predict(y, H, m, freq, start, name):
    q = np.asarray(B.base(y, H, m, freq, start, name), float)
    try:
        r = _adjust(np.asarray(y, float), H, start, q.copy())
        if r.shape == q.shape and np.isfinite(r).all(): return r
    except Exception: pass
    return q
