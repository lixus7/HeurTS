import datetime as dt
import numpy as np
import base

_cache = {}
D = 96
W = 7*D
CNY = {2017: dt.date(2017, 1, 28), 2018: dt.date(2018, 2, 16)}


def winter(day):
    return np.cos(2*np.pi*(day-20)/365)


def prepare(past):
    table = {}
    for name, v in past['series'].items():
        a = np.asarray(v, float).reshape(-1, D)
        dates = [past['first'][name]+dt.timedelta(days=i) for i in range(len(a))]
        live = np.array([d.day != 31 for d in dates])
        tail = a[live][-7:].flatten()
        mu, s = a.mean(1), a.std(1)
        ok = live & (s > 0)
        if not ok.any():
            continue
        scale = np.median(s[ok])
        good = ok & (s < 2*scale)
        center = np.median(mu[good][-14:])

        # Pool centered days. Keep changes in meter level out of the profile.
        z = (a-mu[:, None])[good]
        age = np.arange(len(a), 0, -1)[good]
        shape = np.average(z, 0, np.exp(4*np.cos(2*np.pi*age/365)))

        oil = None
        if name == 'oil temperature':
            t = np.array([d.timetuple().tm_yday for d in dates])
            co = np.polyfit(winter(t[ok]), mu[ok], 1)
            r = a - np.polyval(co, winter(t))[:, None]
            r[~ok] = np.nan
            oil = co, r.ravel()
        table[name] = tail, shape, scale, center, oil
    # Reactive power can change independently of the demand for real power.
    active, _, spread, _, _ = table['high useful load']
    means = active.reshape(7, D).mean(1)
    steady = abs(means[-2:].mean()-np.median(means[:-2])) < spread
    return table, steady


def temperature(y, u, h, day, z, oil):
    co, a = oil
    season = np.polyval(co, winter(day+u/D))
    r = y - season[:W] - np.tile(z, 7)
    level = r.mean()/4
    p = level + (r[-1]-level)*np.exp(-h/D)

    # Same clock slot, four weather features and five forecast leads.
    i = np.arange(D+u[0]%D, len(a)-D, D)
    d = a[i[:, None]+np.arange(-D, D)]
    d = d[np.isfinite(d).all(1)] - np.tile(z, 2)

    def features(x):
        now = x[..., -1]
        return np.stack([now, now-x[..., -1-4], now-x[..., -1-4*4],
                         x[..., -D:].mean(-1)], -1)

    X = features(d[:, :D])
    f = features(r)
    w = 1/(1+np.mean(((X-f)/X.std(0))**2, 1))
    knots = np.array([6, 12, 24, 48, D])
    Y = d[:, D+knots-1]-X[:, :1]
    B = X.T*w
    beta = np.linalg.solve(B@X + np.eye(4)*w.sum()/4, B@Y)
    pred = np.interp(h, np.r_[0, knots], np.r_[0, f@beta])+r[-1]
    p += np.clip((D+D//2-h)/D, 0, 1)*(pred-p)
    return p+season[W:]+np.resize(z, len(h))


def load(y, u, h, start, name, b, z, scale, center, steady):
    low = name.startswith('low')
    runs = np.r_[0, 1+np.flatnonzero(np.diff(y)), W]
    hold = W-runs[-2]
    if hold >= D and (low or y[-1] != 0):
        return np.full_like(b, y[-1])
    if name == 'high useless load':
        zero = (y == 0).reshape(7, D).mean(1)
        if zero[-1] > .5 and (zero.mean() > .5 or (steady and zero[-2] > .5)):
            return y[-4:].mean()*np.exp(-h/12)
    if hold >= D or (low and hold >= 24):
        return b

    bad = np.zeros(W, bool)
    if not low:
        for i in np.flatnonzero(np.diff(runs) >= 24):
            bad[runs[i]:runs[i+1]] = True
    stuck = bad & (y != 0)
    if stuck.mean() > .5:
        return b

    # Estimate the level on a common, holiday-adjusted scale.
    effect = np.zeros(len(u))
    if not low and start.year in CNY:
        day = (start.date()-CNY[start.year]).days + u//D
        drop = (.18 if 'useful' in name else .3)*max(0., np.median(y))
        effect = drop*np.interp(day, [-9, -1, 2, 12], [0, 1, 1, 0])
    x = y + effect[:W]
    sparse = bad.mean() > .5
    if not sparse:
        a = np.where(bad, np.nan, x).reshape(7, D)
        a = a[np.isfinite(a).any(1)]
        a -= np.nanmedian(a, 1)[:, None]
        seen = np.isfinite(a).any(0)
        local = z.copy()
        local[seen] = np.nanmedian(a[:, seen], 0)
        local = (np.roll(local, 1)+local+np.roll(local, -1))/3
        local -= local.mean()
        z = (z+local)/2 if low else (2*z+local)/3
    r = (x-np.tile(z, 7))[~bad]
    if len(r) < 24:
        return b
    week = np.median(r)
    last = r[-D:].mean()
    recent = r[-24:].mean()
    level = (last+week)/2
    tau = D/2
    if not low:
        recent = (r[-4:].mean()+recent)/2
        gap = abs(recent-week)/scale
        tau = max(24, D/(1+(gap/2)**2))
        if sparse:
            level, tau = week, 24
        elif not bad[-1] and stuck[-2*D:].any() and abs(last-week) > 3*scale:
            # The meter resumed on a different level.
            level, tau = last, D
        elif (steady and 'useless' in name and not bad[-2*D:].any()
              and week-last > 3*scale and week-r[-2*D:-D].mean() > 2*scale):
            # Two days of depressed readings can indicate a new operating level.
            level, tau = (3*last+week)/4, D
        elif last > max(week, center) + 3*scale:
            level = week
    if bad[-1]:
        recent, tau = x[-1], 24
    p = recent + (x[-1]-z[-1]-recent)*np.exp(-h/4)
    p += np.resize(z, len(h))-effect[W:]
    if low and abs(recent-week) > 2*np.median(y.reshape(7, D).std(1)):
        return b+(p-b)*np.exp(-h/(2*D))
    p += (level-recent)*(1-np.exp(-h/tau))
    # Keep more of the long-context base on ordinary operating days.
    if not low and gap < 2 and not bad.any() and not effect.any():
        return (b+p)/2
    return p


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        key = past['key']
        if key not in _cache:
            _cache.clear()
            _cache[key] = prepare(past)
        table, steady = _cache[key]
        tail, shape, scale, center, oil = table[name]
        slot = start.hour*4+start.minute//15
        # The 31st repeats the last sample of the 30th. Skip it in history.
        left = D-slot if start.day == 31 else 0
        if left >= H:
            return np.full_like(q, y[-1])
        if left:
            slot = 0
            start += dt.timedelta(days=1)
        # Match the meter precision across midnight before detecting holds.
        x = np.r_[tail[slot:], np.asarray(y[-slot:], np.float32)] if slot else tail
        u = np.arange(-W, H-left)+slot
        h = np.arange(1, H-left+1)
        b = q[:, left:].mean(0)
        z = np.roll(shape, -slot)
        if oil is not None:
            p = temperature(x, u, h, start.timetuple().tm_yday, z, oil)
        else:
            p = load(x, u, h, start, name, b, z, scale, center, steady)
        weight = .9
        if name in ('low useful load', 'middle useful load'):
            weight = .7
        if oil is not None or name == 'low useless load':
            weight = .5
        if np.ptp(p) == 0:
            weight = 1
        # Shift the nine quantiles together, preserving order and spread.
        out = q.copy()
        out[:, left:] += weight*(p-b)
        if left:
            out[:, :left] = y[-1]
        else:
            i = (31-start.day)*D-slot
            if i < H and (start+dt.timedelta(days=31-start.day)).day == 31:
                out[:, i:i+D] = out[:, i-1:i]
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
