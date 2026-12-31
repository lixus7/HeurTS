"""Five-minute flow on District 3 freeways."""
import datetime as dt
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import ndtri
import base

_cache = {}
D = 288
HR = D // 24
Q = ndtri(np.arange(1, 10)/10)[:, None]
VET = dt.date(2018, 11, 12)
THANKS = dt.date(2018, 11, 22)
SPECIAL = [VET] + [THANKS + dt.timedelta(i) for i in range(-3, 2)]
LOOKUP = {date: i+7 for i, date in enumerate(SPECIAL)}


def _prepare(past):
    series = past['series']
    first = past['first']
    if isinstance(first, dict):
        first = next(iter(first.values()))
    raw = np.stack(list(series.values()))
    n, size = raw.shape
    days = np.arange(size//D)
    wd = (days+first.weekday()) % 7
    data = raw[:, :len(days)*D].reshape(n, -1, D)
    sd = data.std((1, 2))[:, None, None]

    # Exclude Labor Day weekend and scheduled exceptions from normal days.
    normal = (days >= 3) & ~np.isin(days, [(d-first.date()).days for d in SPECIAL])
    groups = [days[normal & (wd == i)] for i in range(7)]
    recent = days[normal][-7:]
    totals = data.mean(2)
    usual = np.stack([np.median(totals[:, g], 1) for g in groups], 1)
    ratio = totals / usual[:, wd]
    drift = np.median(ratio[:, recent], 1, keepdims=True)
    # Only rescale older days for substantial, sustained level shifts.
    change = np.clip((abs(drift-1)-.05)/.1, 0, 1)
    profiles = []
    for g in groups:
        scale = 1 + change*(drift/ratio[:, g].clip(.5, 2)-1)
        b = data[:, g]*scale[:, :, None]
        med = np.median(b, axis=1, keepdims=True)
        gap = smooth(b-med, 2)
        w = 1/(1+(gap**2).mean(2, keepdims=True)/(.25*sd)**2)
        b = med + np.clip(b-med, -.6*sd, .6*sd)
        profiles.append((b*w).sum(1)/w.sum(1))
    t = np.stack(profiles, 1)

    # Within each group preserve shared peaks, smooth day-specific differences.
    detail = []
    for block, width, contrast in ((t[:, :5], .7, 4), (t[:, 5:], 1, 3)):
        common = block.mean(1, keepdims=True)
        curve = smooth(common, width)
        detail.append(common-curve)
        block[:] = curve + smooth(block-common, contrast)

    week = 7*D
    same = (raw[:, -week:] == raw[:, -2*week:-week]).all(1)
    level = t.mean((1, 2), keepdims=True)
    v = t.reshape(n, -1)
    v = v/np.linalg.norm(v, axis=1, keepdims=True)
    distance = np.sqrt(np.maximum(2-2*v@v.T, 0))
    weights = np.exp(-distance/.05)*(~same)
    weights /= weights.sum(1, keepdims=True)

    def peers(x):
        return (weights@x.reshape(n, -1)).reshape(x.shape)

    diff = (t[:, :5]-t[:, :4].mean(1, keepdims=True))/level
    correction = level*(peers(diff)-diff)
    t[:, :4] += .7*correction[:, :4]
    t[:, 4] += .3*correction[:, 4]
    shift = smooth((data[:, recent]-t[:, wd[recent]])/level, 5)
    t += level*peers(shift.clip(-.15, .15).mean(1, keepdims=True))

    # Recover five-minute features repeated across hours or nearby profiles.
    r = np.concatenate(detail, 1)
    pulse = np.tile(r.reshape(n, 2, -1, HR).mean(2), 24)
    fine = .7*pulse + .3*level*peers((r-pulse)/level)
    t[:, :5] += fine[:, :1]
    t[:, 5:] += fine[:, 1:]

    mon, tue, wed, thu, fri, sat, sun = t.transpose(1, 0, 2)
    vet = .6*mon + .4*sun
    day = (VET-first.date()).days
    if 0 <= day < len(days):
        delta = smooth(data[:, day]-vet, 4)/level[:, 0]
        vet += .5*delta.clip(-.25, .25)*level[:, 0]
    effect = vet-mon
    special = [vet, mon+.5*effect, tue+.5*effect, fri+effect, .9*sun, sat]
    curves = np.concatenate((t, np.stack(special, 1)), 1).clip(0)

    # Some stations replay a shared weekly template, even on holidays.
    pos = (np.arange(-week, 0)+size+first.weekday()*D) % week
    fixed = raw[same, -week:][:, np.argsort(pos)].reshape(-1, 7, D)
    curves[same] = fixed[:, list(range(7))+[d.weekday() for d in SPECIAL]]
    curves = curves.reshape(n, -1)
    templates = np.unique(curves[same], axis=0)
    coarse = smooth(curves, 2).T.astype('float32', order='C')
    return {k:i for i,k in enumerate(series)}, curves, coarse, templates, sd.ravel()


def _forecast(y, H, start, name, prepared):
    index, curves, coarse, templates, sigma = prepared
    k = index[name]
    s = sigma[k]
    n = len(y)
    pos = start.hour*HR + start.minute//5
    offset, slot = np.divmod(pos+np.arange(-n, H), D)
    ids = []
    for i in range(int(offset[0]), int(offset[-1])+1):
        d = start.date() + dt.timedelta(days=i)
        ids.append(LOOKUP.get(d, d.weekday()))
    times = np.asarray(ids)[offset-offset[0]]*D+slot
    if len(templates):
        match = templates[:, times[:n]] == y
        j = match.sum(1).argmax()
        if match[j].mean() > .9 and match[j, -HR:].all():
            return np.tile(templates[j, times[n:]], (9, 1))

    # Switch shapes only when another station fits appreciably better.
    z = curves[k, times]
    a = coarse[times[1:n:3]]
    b = smooth(y, 2)[1::3]
    norm = np.sqrt((a*a).sum(0)).clip(1)
    length = max(np.linalg.norm(b), 1)
    dist = np.sqrt(np.maximum(1-(b@a/norm/length)**2, 0))
    j = dist.argsort()[:10]
    mix = np.clip((dist[k]-dist[j[0]]-.02)/.15, 0, 1)
    if mix:
        w = np.exp((dist[j[0]]-dist[j])/.02)
        other = (w/norm[j]) @ curves[j[:, None], times] * (length/w.sum())
        z += mix*(other-z)

    x, p = z[:n], z[n:]
    g = smooth(y-x, 4)
    u, v = g[-2*D:].reshape(2, D)
    strength = np.clip(np.mean(u*v)/(np.mean(g[-2*D:]**2)+.05*s*s), 0, 1)
    w = np.exp(np.arange(-n, 0)/D)/(1+(g/s/.5)**2)
    scale = 1+(.3+.7*strength)*(w@(y-x))/max(w@x, 1)
    err = y-x*scale
    cycle = smooth(err[-2*D:].reshape(2, D).mean(0), HR//2, mode='wrap')*strength
    lead = np.arange(H)
    p = scale*p + cycle[lead % D]

    # Large errors persisting over one and two hours can outlast a peak.
    e = err[-2*HR:] - cycle[-2*HR:]
    hour = e[-HR:].mean()
    weight = np.clip(hour*e.mean()/(.75*s)**2, 0, 1)
    p += .15*(e[-1]+e[-4:].mean())*np.exp(-(lead+1)/4)
    p += .3*(1-weight)*hour*np.exp(-(lead+1)/HR)
    flow = p/max(x[-2*HR:].mean()*scale, 1)
    p += .9*weight*e.mean()*np.exp(-(lead+1)/(8*HR))*flow.clip(0, 1.5)
    p = p.clip(0)
    spread = np.sqrt(np.mean(np.diff(y)**2)/2 + np.median(np.abs(g))**2)
    sd = spread*np.sqrt(p/max(y.mean(), 1))
    return np.maximum(p+Q*sd, 0)


def predict(y, H, m, freq, start, name, past):
    try:
        key = past['key']
        if key not in _cache:
            _cache.clear()
            _cache[key] = _prepare(past)
        q = _forecast(np.asarray(y, float), H, start, name, _cache[key])
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
