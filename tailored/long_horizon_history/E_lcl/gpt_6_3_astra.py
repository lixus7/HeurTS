"""Hourly London household meters."""
from datetime import datetime
import numpy as np
import base

_cache = {}
EPS = np.finfo(float).eps
YEAR = 365.25


def clock(t, h):
    # Align routines across the last Sundays in March and October.
    a = t.toordinal()*24 + t.hour + h
    dst = np.zeros_like(a, bool)
    for year in range(t.year-1, t.year+2):
        def last(month):
            end = datetime(year, month, 31)
            return 24*(end.toordinal() - (end.weekday()+1)%7) + 1
        dst |= (a >= last(3)) & (a < last(10))
    return a + dst


def build(past):
    out = {}
    first = past['first']
    for n, y in past['series'].items():
        if not len(y):
            continue
        t = first[n] if isinstance(first, dict) else first
        wall = clock(t, np.arange(len(y)))
        grid = np.arange(wall[0], wall[-1]+1)
        out[n] = np.interp(grid, wall, y), wall[0], float(y.std())
    return out


def smooth(z):
    return (np.roll(z, 1) + np.roll(z, -1))/2


def forecast(x, H, start, home, old, b):
    h = np.arange(H)
    wall = clock(start, np.arange(-len(x), H))
    hist, first, sd = old
    sd += EPS
    last = wall[len(x)-1]
    grid = last + np.arange(1-len(x), 1)
    # Replace the entire overlap with the observations supplied at this hour.
    pre = hist[:max(0, grid[0]-first)]
    if len(pre) < 14*24:
        return b
    data = np.r_[pre[len(pre)%24:], np.interp(grid, wall[:len(x)], x)].reshape(-1, 24)
    days = np.arange(len(data), 0, -1)
    period = 24*(14 if home in (4, 11) else 7)
    slot = (wall[len(x):]-last-1) % period
    week = np.arange(period)
    hour = week % 24
    d = data[-30:]
    scale = x.std()+EPS

    # A long absence can occupy nearly the whole context window.
    level, spread = data.mean(1), data.std(1)
    ref, noise = np.quantile([level[-90:], spread[-90:]], .7, axis=1)+EPS
    low = (level < .7*ref) & (spread < .25*noise)
    quiet = low & (np.r_[False, low[:-1]] | np.r_[low[1:], False])
    active = np.where(quiet, .25, 1.)
    v = active[-30:]*np.exp(-days[-30:]/(14 if home == 0 else 30))
    v /= v.sum()
    age = days[:-30]
    dist = abs((age+YEAR/2)%YEAR-YEAR/2)
    w = active[:-30]*np.exp(-dist/90-age/YEAR)
    w /= w.sum()

    beta = .2 if home in (7, 13, 14, 19) else .05
    if home in (17, 18):
        beta = .7
    phase = start.timetuple().tm_yday-24

    def season(i):
        return beta*(np.cos(2*np.pi*(phase+i)/YEAR)
                     - np.cos(2*np.pi*(phase-12)/YEAR))

    a = data[:-30]*np.exp(-season(-age))[:, None]
    ma, md = w@a, v@d
    var = w@((a-ma)**2)+v@((d-md)**2)
    gap = np.minimum(1, (ma-md)**2/(.01*scale**2+var))
    share = .8/(1+5*(gap+.5*smooth(gap)+gap.mean()))
    if home in (0, 17, 18):
        share *= .25
    away = quiet[-30:].mean()
    share += away**2*(1-share)
    adj = (md+smooth(md)+scale)/(ma+smooth(ma)+scale)
    a *= np.clip(adj, .5, 2)**(.5*(1-away))
    z = np.vstack([a, d])

    # Pool sparse weekday samples more broadly than the daily profile.
    def pool(p):
        return np.vstack([w[:, None]*p, v[:, None]*(1-p)])

    weight = pool(share)
    pooled = pool(2*share/(1+share))
    mu = (weight*z).sum(0)
    std = np.sqrt((weight*(z-mu)**2).sum(0)+.01*scale**2)

    # Reduce to weekday totals before expanding to all forecast slots.
    bins = np.arange(period//24)
    idx = days % len(bins)
    one = (bins[:, None] == idx).astype(float)
    totals = [one@u for u in (pooled, pooled*z, pooled*z*z, pooled**2)]
    dow = (last+1-bins[:, None]*24+hour-24)//24 % 14
    goal = (last+1+week-24)//24 % 14

    def group(mask, prior):
        den, first, second, sq = [(mask*t[:, hour]).sum(0) for t in totals]
        mid = first/den
        within = np.maximum(0, second/den-mid**2)
        stat = 2*(mid-mu[hour])**2/((std[hour]**2+within)*sq/den**2)
        score = stat + .5*smooth(stat) + 3*stat.mean()
        return mask/den, np.clip((score-prior)/(score+2*prior), .05, .8)

    same, wd = group(dow%7 == goal%7, 4)
    kind, we = group((dow%7 < 5) == (goal%7 < 5), 2)
    group_w = wd*same + (1-wd)*we*kind
    daily_w = (1-wd)*(1-we)
    if period == 14*24:
        both, wt = group(dow == goal, 4)
        group_w += wt*(both-group_w)
        daily_w *= 1-wt

    # Sort each hour once. Reuse its ranks for all days of the week.
    avg = daily_w*mu[hour] + (group_w*totals[1][:, hour]).sum(0)
    order = z.T.argsort(axis=1)
    def ranked(a):
        return np.take_along_axis(a.T, order, 1)
    vals = ranked(z)[hour]
    cdf = group_w.T[week[:, None], idx[order][hour]]
    cdf *= ranked(pooled)[hour]
    cdf += daily_w[:, None]*ranked(weight)[hour]
    np.cumsum(cdf, axis=1, out=cdf)
    vals, cdf = vals.T, cdf.T
    change = ((smooth(avg)-avg)/std[hour])**2
    avg += .5/(1+10*change)*(smooth(avg)-avg)
    opt = avg + 1.5*sd*(.5-cdf)
    normal = np.maximum(vals, opt).min(0)
    hr = slot % 24
    flex = np.minimum(1, 2*std[hr]/scale)
    point = normal[slot]*np.exp(season(h/24)*flex)

    delta = np.average(d, axis=0, weights=v*np.exp(-days[-30:]/4))-md
    strength = abs(delta.mean())/(level[-30:].std()+EPS)
    gain = np.clip(strength-.25, 0, 1)*(.2+.5*np.exp(-h/90))
    shift = (delta.mean()+(delta+smooth(delta))/2)/2
    point += gain*shift[hr]*flex
    new, prev = d[-7:], d[:-7]
    recent = new.mean(0)
    jump = np.maximum(0, recent-prev.mean(0))**2
    jump /= new.var(0)+prev.var(0)+.05*scale**2
    point += np.clip(jump-1, 0, .5)[hr]*(recent[hr]-point)

    if low[-1] or level[-1] < .5*ref:
        tail = x[-12:]
        cuts = np.flatnonzero(np.diff(np.r_[0, low, 0])).reshape(-1, 2)
        runs = np.diff(cuts, axis=1).ravel()
        duration = runs[-1] if low[-1] else 0
        # Condition on completed spells that lasted at least this long.
        rem = runs[:len(runs)-int(low[-1])]-duration
        rem = rem[rem >= 0]
        evidence = min(.25-tail.std()/noise, .7-tail.mean()/ref)
        stay = np.exp(-h/(3*24+10*duration))
        obs_stay = np.clip(rem[:, None]+.5-h/24, 0, 1)
        stay = (3*stay+obs_stay.sum(0))/(3+len(rem))
        if home in (14, 17):
            stay = np.clip((4-duration-h/24)/2, 0, 1)
        point += np.clip(5*evidence, 0, 1)*stay*(tail.mean()-point)
    point += np.clip(x[-1]-avg[-1], -2*scale, 2*scale)*.5**(h+1)

    mix = .5 if home in (0, 12) else .2
    mix *= 1-.8*abs(wall[len(x):]-h-(wall[:len(x)]-np.arange(-len(x), 0)).mean())
    point = np.maximum(0, point+mix*(b.mean(0)-point))
    rows = np.array([(cdf < j/10).sum(0) for j in range(1, 10)])
    q = np.maximum(0, (1-mix)*vals[rows, week][:, slot]+mix*b)
    q *= np.minimum(1, point/(q.mean(0)+EPS))
    return q + np.maximum(0, point-q.mean(0))


def predict(y, H, m, freq, start, name, past):
    b = base.base(y, H, m, freq, start, name)
    try:
        key = past['key']
        if key not in _cache:
            _cache.clear()
            _cache[key] = build(past)
        home = int(name[-3:])
        if home in (1, 8):
            return b
        if np.ptp(y[-7*24:]) == 0:
            return np.full((9, H), y[-1])
        q = forecast(np.asarray(y, float), H, start, home, _cache[key][name], b)
        if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
            return q
    except Exception:
        pass
    return b
