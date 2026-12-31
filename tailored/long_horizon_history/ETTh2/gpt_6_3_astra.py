"""Hourly transformer forecasts, aligned to the local calendar."""
import datetime as dt
import numpy as np
import base

_cache = {}
_FEST = tuple(map(dt.datetime.fromisoformat, ('2017-01-28', '2018-02-16')))
_DAY = dt.timedelta(days=1)


def _angle(day):
    return (day - 21) * (2*np.pi/365)


def _stats(x, name, first):
    a = x.astype(float).reshape(-1, 24)
    pos = np.arange(len(a))
    avg = a.mean(1)
    hours = a - avg[:, None]
    active = np.ptp(a, axis=1) > 0
    normal = np.median(a)
    mad = np.median(abs(a - normal))
    oil = name.startswith('oil')
    if oil:
        normal = np.median(avg + 15*np.cos(_angle(first.timetuple().tm_yday + pos)))
    else:
        offset = pos - (_FEST[0] - first).days
        active &= (offset < -9) | (offset > 15)
    # Only smooth the part of last year near this forecast.
    idx = len(a) - 365
    near = active & (abs(pos-idx) <= 30)
    sample = near if near.sum() >= 7 else active
    prior = np.median(hours[sample], axis=0) if sample.any() else hours.mean(0)
    curve = None
    if idx >= 0 and 'useless' in name and not name.startswith('low'):
        days = pos[active & (abs(pos-idx) <= 60)]
        if len(days):
            smooth = [np.median(avg[active & (abs(pos-i) <= 12)]) for i in days]
            curve = days-idx, smooth
    return normal, mad, curve, prior


def _history(past, name):
    key = past['key']
    if key not in _cache:
        _cache.clear()
        _cache[key] = {}
    d = _cache[key]
    if name not in d:
        f = past['first']
        d[name] = _stats(past['series'][name], name, f[name] if isinstance(f, dict) else f)
    return d[name]


def _adjust(y, H, start, name, q, past):
    normal, mad, curve, prior = _history(past, name)
    oil = name.startswith('oil')
    low = name.startswith('low')
    reactive = 'useless' in name
    a = y.reshape(-1, 24)
    flat = np.ptp(a, axis=1) == 0
    stuck = flat & (a[:, 0] != 0)
    active = ~stuck if stuck.sum() >= 5 and not flat[-1] else np.ones_like(flat)
    scale = np.median(a[active].std(axis=1))
    # Remove the same seasonal path from history that we add to forecasts.
    t = np.arange(-len(y), H)/24
    angle = _angle(start.timetuple().tm_yday + start.hour/24 + t)
    if oil:
        trend = normal - 15*np.cos(angle)
    else:
        swing = np.sin(angle)
        trend = np.zeros_like(t) if low else scale*(1-np.where(swing > 0, 1, 2)*swing**2)
        if curve is not None:
            # Switching can change the absolute level of reactive power.
            change = np.interp(t + start.hour/24, *curve) - trend
            trend += .5*np.clip(change - np.median(change), -2*scale, 2*scale)
        depth = 1.5*np.sign(np.median(y)) if low else (3 if reactive else 2.5)
        for festival in _FEST:
            offset = (start-festival)/_DAY
            day = offset + t
            holiday = np.minimum(np.clip((day+9)/8, 0, 1), np.exp(-np.maximum(day-2, 0)/12))
            trend -= holiday * depth * scale * (1 - .5*np.clip(offset/12, 0, 1))

    x = a - trend[:len(y)].reshape(a.shape)
    mid = x.mean(axis=1)
    residual = x - mid[:, None]
    use = residual[~flat] if (~flat).sum() >= 5 else residual
    k = len(use)//6
    profile = np.sort(use, axis=0)[k:len(use)-k].mean(axis=0)
    if not low and scale > 0:
        profile += (np.roll(prior, -start.hour) - profile)/3
    profile -= profile.mean()

    h = np.arange(1, H+1)
    age = np.arange(len(a)-1, -1, -1)
    memory = 24 if oil else (3 if low else (5 if reactive else 7))
    weight = np.exp(-age/memory)
    transition = 2*24 if reactive and not low else 24
    mix = .9*(1 - np.exp(-h/transition))
    if not oil:
        center = np.median(mid[active])
        recent = np.median(mid[-5:])
        unit = max(scale, np.finfo(float).eps)
        if low:
            # A sudden step after a quiet week makes the old level unreliable.
            if (not reactive and abs(mid[-1]-recent) > 2*unit
                    and np.median(abs(mid[-7:]-recent)) < unit):
                mix *= 1 - np.exp(-h/(7*24))
            if abs(mid[-1]) > abs(center):
                weight *= np.exp(-abs(mid-mid[-1])/(3*unit))
            elif abs(center-recent) > 2*unit:
                mix *= .5
        elif (not flat[-1] and (abs(mid[active]-center) > 3*unit).sum() >= 5
              and abs(mid[-1]-center) < 6*unit and a[-1].std() < 3*unit):
            weight = np.exp(-age/3 - abs(mid-mid[-1])/(2*unit))
            mix = .9
        elif (abs(recent-center) > 2*unit and (recent-center)*(mid[-1]-center) > 2*unit**2
              and mid[-5:].std() < 2*unit):
            weight[:-5] *= .1
        else:
            weight /= 1 + ((mid-center)/(2*unit))**4
        # Keep the baseline near abrupt changes still visible in the last hours.
        if (reactive and not low and scale > 0 and a[-1].std() > 2*scale
                and abs(x[-1, -6:].mean()-center) > 4*scale):
            mix *= .1
    if not low:
        weight[flat] *= .1
    weight[~active] = 0
    level = np.average(mid, weights=weight)
    if oil:
        level /= 3
    local = trend[len(y):] + np.resize(profile, H) + level

    if oil:
        local += (x[-1]-profile-level)[-3:].mean()*np.exp(-h/24)
    extreme = not oil and abs(y[-1]-normal) > 6*mad
    if reactive and (a[-5:] == 0).mean() > .8 and (a[-1] == 0).mean() > .5:
        local, mix = 0, 1
    elif extreme and stuck[-1] and not stuck[-3:].all() and (start-_DAY).day != 31:
        local, mix = y[-1], .75
    elif flat[-3:].all() or (low and flat.mean() > .5 and flat[-1]):
        local, mix = y[-1], 0 if low else .75
    elif stuck[-10:].sum() >= 5 and not flat[-1]:
        # Recovery can start in the middle of the last 24 hours.
        last = x[-1] - profile
        if flat[-2]:
            last = last[a[-1] != a[-2, -1]]
        local += np.mean(last) - level
        mix = .9

    out = q + mix*(local - q.mean(axis=0))
    if extreme and stuck[-3:].all():
        prob = stuck.mean()**3 * (1 - np.exp(-h/(2*7*24)))
        out += prob * (normal - out.mean(0))
    # On the 31st the recorder holds one value throughout the day.
    for j in range(-start.hour, H, 24):
        if (start + dt.timedelta(hours=j)).day == 31:
            block = out[:, max(0, j):j+24]
            block[:] = y[-1] if j <= 0 else (block[:, :1]+block.mean(1, keepdims=True))/2
    return out


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(under='ignore'):
            out = _adjust(np.asarray(y, float), H, start, name, q, past)
        if out.shape == (9, H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
