"""Hourly profiles and load regimes for the Waterloo homes."""
import datetime as dt
import numpy as np
import base

_cache = {}
DAY = 24
WEEK = 7*DAY
TOL = 2e-6
RUN = 8
HIGH = .975


def _smooth(a):
    return (np.roll(a, 1) + 2*a + np.roll(a, -1))/4


def _valid(days):
    return np.median(abs(np.diff(days, 2, axis=1)), axis=1) > TOL


def _profile(days):
    a = (days.mean(0) + np.median(days, axis=0))/2
    return (a + _smooth(a))/2


def _contrast(a, wk):
    if min(wk.sum(), (~wk).sum()) < 2:
        return np.zeros(DAY)
    return _profile(a[wk]) - _profile(a[~wk])


def _history(x, first):
    # Only complete local days. Keep the raw trace for gap detection.
    x = np.asarray(x, float)
    off = (-first.hour) % DAY
    a = x[off:off+(len(x)-off)//DAY*DAY].reshape(-1, DAY)
    wk = (np.arange(len(a))+first.weekday()+(off > 0)) % 7 >= 5
    ok = _valid(a)
    a, wk = a[ok], wk[ok]
    low = np.quantile(a, .2, axis=1)
    quiet = a[a.mean(1) <= np.quantile(a.mean(1), .75)]
    recent = _profile(a[-4*7:])
    ref = _profile(quiet), quiet.mean(), np.quantile(quiet, .1), recent
    extra = _profile(a-low[:, None])
    linear = abs(np.diff(x, 2)) < TOL
    l, r = np.flatnonzero(np.diff(np.r_[False, linear, False])).reshape(-1, 2).T
    complete = (r-l >= RUN) & (r < len(linear))
    hours = (r[complete]+1+first.hour) % DAY
    stop = hours[0] if len(hours) >= 2 and np.ptp(hours) == 0 else None
    lengths = (r-l)[complete & (r-l >= DAY)]
    typical = np.median(lengths) if len(lengths) else None
    return (a, wk, low, _contrast(a, wk), ref, extra,
            np.quantile(x, [1-HIGH, HIGH]), (stop, typical))


def _ramp(y, p, h, bounds, gaps, hour):
    linear = abs(np.diff(y, 2)) < TOL
    run = len(linear) - np.flatnonzero(np.r_[True, ~linear])[-1]
    if run < RUN:
        return p
    stop, typical = gaps
    slope = (y[-1]-y[-1-run])/run
    if stop is not None and run < DAY:
        left = (stop-hour+1) % DAY
        if run+left < DAY:
            return np.where(h <= left, y[-1]+slope*h, p)
    bound = bounds[int(slope > 0)]
    left = (bound-y[-1])/slope if slope else run
    limit = min(2*run, WEEK)
    if typical is not None:
        # Allow a day of uncertainty around the usual end of a long gap.
        limit = min(limit, DAY + max(0, typical-run))
    duration = np.clip(left, 12, limit)
    line = np.clip(y[-1]+slope*np.minimum(h, duration), 0, y.max())
    return p + np.exp(-(h/duration)**2)*(line-p)


def _summer(y, b, start, h, hour, evening, ref, shift):
    if start.month < 6:
        return b
    shape, mean, low, recent = ref
    floor, top = np.quantile(y, [.1, HIGH])
    sustained = np.lib.stride_tricks.sliding_window_view(y, 4).min(1)
    count = (sustained > (floor+top)/2).sum()
    if count < (12 if evening else 2):
        return b
    wave = np.cos((hour-(18 if evening else 14))*np.pi/12)
    if not evening:
        wave = 2*np.maximum(wave, 0)-2/np.pi
    gap = (start-dt.datetime(start.year, 7, 20)).days
    season = np.clip(np.exp(((gap-12)**2-(gap+h/DAY)**2)/(2*(6*7)**2)), .25, 2)
    # Split the rise in the low quantile between steady and seasonal load.
    rise = max(0, floor-low)/2
    excess = max(0, (y.mean()+y[-2*WEEK:].mean())/2-mean-rise)
    # Retain the household's own peak hours within the broad cooling window.
    load = excess*season*(1+wave)*recent[hour]/recent.mean()
    target = np.maximum(floor, shape[hour]-shape.mean()+mean+rise+load+2*shift)
    return b + .75*min(1, count/6)*(1-np.exp(-h/12))*(target-b)


def _local(y, b, start, name, hist):
    h = np.arange(1, len(b)+1)
    clock = h-1+start.hour
    hour = clock % DAY
    weekend = (clock//DAY + start.weekday()) % 7 >= 5
    a, wk, low, diff, ref, extra, bounds, gaps = hist
    shift = diff[hour]*(weekend-2/7)/4
    days = y.reshape(-1, DAY)
    good = _valid(days)
    days = days[good]
    p = b
    if len(days) < 3:
        return _ramp(y, b, h, bounds, gaps, start.hour)
    lo = np.quantile(days, .2, axis=1)
    if name == 'homes_004':
        # A step can change the floor within hours. Avoid following spikes.
        floor = np.median(lo[-2:])
        tail = y[-6:]
        last = np.quantile(tail, .2)
        steady = tail.std() < .05*tail.mean()
        confidence = 1
        if last-floor > .1*floor:
            if not steady:
                return b
            # A daytime plateau may just be a large appliance.
            hours = (start.hour-1-np.arange(len(tail))) % DAY
            if not (hours < 6).any():
                confidence = .5
        if steady or last < floor:
            floor = last if abs(last-floor) > .1*floor else lo[-1]
        center = np.median(lo)
        spread = np.ptp(np.quantile(lo, [.1, .9]))
        if floor > 0 and max(spread, abs(center-floor)) >= .2*min(center, floor):
            w = 1 if center-floor < .2*center else np.exp(-h/WEEK)
            # Keep the base when its predicted low already tracks the step.
            blocks = np.resize(b, ((len(b)+DAY-1)//DAY, DAY))
            pred = np.quantile(blocks, .2, axis=1).repeat(DAY)[:len(b)]
            w = confidence*w*np.minimum(1, abs(pred-floor)/(.05*floor))
            p = b + w*(floor + extra[hour] - b)
    elif name == 'homes_006':
        level = np.median(lo[-3:])
        same = (low > level/2) & (low < 2*level)
        if same.sum() >= 2 and (~same).sum() >= 3:
            r, w = a[same], wk[same]
            adj = _contrast(r, w)[hour]*(weekend-w.mean())/2
            if (~same[-len(lo):]).sum() >= 3:
                p = b + .9*(_profile(r)[hour]+adj-b)
            else:
                p = b + adj
        elif lo[-1] > 4*np.median(lo):
            # No complete local day yet at the new level.
            p = (b + days[-1].mean())/2
    elif name == 'homes_003':
        if lo.min() > 0 and np.ptp(lo) > .5*np.median(lo):
            age = np.arange(len(lo))[::-1]
            weights = np.exp(-age/7 - 2*np.log2(lo/lo[-1])**2)
            r = np.average(days, axis=0, weights=weights)
            near = (r+_smooth(r))/2
            far = _smooth(days.mean(0))
            w = np.exp(-h/WEEK)
            idx = (h-1) % DAY
            p = b + .9*w*(near[idx]-b) + .6*(1-w)*(far[idx]-b)
        p = p + 2*shift
    elif name == 'homes_002':
        p = b + shift
        if len(days) < .9*len(good) and not good[-7:].all():
            # The ramp can bias the base even after reporting resumes.
            clean = _smooth(days.mean(0))[(h-1) % DAY]
            p = p + np.exp(-h/WEEK)*(clean-p)/2
    else:
        evening = name == 'homes_001'
        p = _summer(y, b+shift if evening else b, start, h, hour, evening, ref, shift)
    return _ramp(y, p, h, bounds, gaps, start.hour)


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        key = past['key']
        if key not in _cache:
            _cache.clear()
            _cache[key] = {}
        if name in ('homes_000', 'homes_007') or m != DAY:
            return q
        cache = _cache[key]
        if name not in cache:
            cache[name] = _history(past['series'][name], past['first'][name])
        b = q.mean(0)
        p = _local(np.asarray(y, float), b, start, name, cache[name])
        p = np.maximum(0, p)
        scale = np.ones_like(p)
        np.divide(p, b-q[0], out=scale, where=b-q[0] > p)
        out = np.maximum(0, p + scale*(q-b))
        if out.shape == (9, H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
