"""Correct weekday contrasts without replacing the forecast level or interval."""
import numpy as np

WEEK = True
FADE = True


def ramp(x):
    return np.clip(x, 0., 1.)


def split(week):
    """Fit a contiguous two-day block. Its boundary need not be midnight."""
    d = week.shape[1]
    # Squared contrast of two vs five days, up to a constant since sum is zero.
    energy = ((week + np.roll(week, -1, axis=0))**2).ravel()
    cs = np.cumsum(np.r_[0., energy, energy[:d-1]])
    cut = np.argmax(cs[d:] - cs[:-d])
    return ((np.arange(7*d) - cut) % (7*d)).reshape(7, d) >= 2*d


def pool(x, on):
    return np.where(on, (x*on).sum(axis=1, keepdims=True)/5,
                    (x*~on).sum(axis=1, keepdims=True)/2)


def center(z):
    return (np.median(z, axis=0) + z.mean(axis=0)) * .5


def calendar(y, q, h, d):
    n = min(len(y)//(7*d), 8)
    if n < 2:
        return q
    x = y[-n*7*d:].reshape(n, 7, d)
    valid = np.isfinite(x)
    if not valid.all():
        if valid.mean() < .6:
            return q
        fill = np.nan_to_num(np.nanmedian(np.where(valid, x, np.nan), axis=0))
        x = np.where(valid, x, fill)

    # Cross-fit both the boundary and the template. Compare only within-week
    # contrasts, so an overall rise in the held-out week cancels out.
    v = x - x.mean(axis=1, keepdims=True)
    scale = abs(v).mean()
    if scale == 0:
        return q
    loo = (v.sum(axis=0) - v)/(n-1)
    masks = np.array([split(row) for row in loo])
    single = 1 - abs(loo-v).mean()/scale
    joint = 1 - abs(pool(loo, masks)-v).mean()/scale
    a = ramp(.5 + 6*(joint-single))
    trust = ramp((joint-.1)/.15)*a
    drift = abs(x[-1] - x[:-1]).mean()
    step = abs(np.diff(x, axis=0)).mean()
    if drift > step:
        trust *= (step/drift)**2
    if not trust:
        return q

    on = split(v.mean(axis=0))
    days = np.take_along_axis(x, np.argsort(~on, axis=0)[None], axis=1)
    broad = np.where(on, center(days[:, :5].reshape(-1, d)),
                     center(days[:, 5:].reshape(-1, d)))
    shape = a*broad + (1-a)*center(x)
    # Retain the forecast's mean at each clock time, adding yesterday as
    # one more observation of the local deviation from the weekly profile.
    delta = q[4] - shape.ravel()[(h-1) % (7*d)]
    t = (h-1) % d
    level = np.bincount(t, delta, minlength=d) + x[-1, -1] - shape[-1]
    level /= np.bincount(t, minlength=d) + 1
    bound = (q[-1]-q[0])*.5
    shift = np.clip(level[t]-delta, -bound, bound)
    return q + trust*h/(h+d)*shift


def fade(y, q, h, d):
    """Reduce long-range oscillations only with weak day and week evidence."""
    n = len(y)//d
    if n < 3 or len(h) <= d:
        return q
    z = y[-n*d:].reshape(n, d)
    if not np.isfinite(z).all():
        return q
    s = z.std()
    if not s:
        return q
    level = z.mean(axis=1, keepdims=True)
    v = z-level
    early, late = v[:n//2].mean(0), v[n//2:].mean(0)
    day = np.sqrt(max(0., (early*late).mean()))/s
    gate = ramp((level.std()/s-.4)/.3)*ramp(1-day/.6)
    if n >= 14 and gate:
        def loss(k):
            return abs(z[k:]-z[:-k]).mean()
        base = np.mean([loss(k) for k in (4,5,6,8,9,10)])
        if not base:
            return q
        gate *= ramp(1-(1-loss(7)/base)/.15)
    if not gate:
        return q
    t = (h-1) % d
    pred = q[4]
    average = np.bincount(t, pred)/np.bincount(t)
    offset = center(z.ravel()) - .5*(q.mean()+pred.mean())
    correction = average[t] - pred + offset*h/(h+.25*len(y))
    bound = (q[-1]-q[0])*.5
    return q + gate*(h/(h+d))**2*np.clip(correction, -bound, bound)


def adjust(y, q, H, m, freq):
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    if not np.isfinite(q).all():
        finite = y[np.isfinite(y)]
        q = np.sort(np.where(np.isfinite(q), q, finite[-1] if finite.size else 0.), axis=0)
    if m < 24 or not str(freq).upper().endswith(('H','T','MIN')) or len(y)<3*m:
        return q
    finite = y[np.isfinite(y)]
    if finite.size < 3*m or finite.min() == finite.max():
        return q
    h = np.arange(1, H+1)
    with np.errstate(all='ignore'):
        out = calendar(y, q, h, m) if WEEK else q
        if FADE:
            out = fade(y, out, h, m)
        if out is q or not np.isfinite(out).all():
            return q
        if finite.min() >= 0:
            out = np.maximum(0., out)
        return out
