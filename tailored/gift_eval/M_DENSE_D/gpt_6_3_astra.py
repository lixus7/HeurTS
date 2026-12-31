import datetime as dt
import numpy as np
import base


def model(y, H, start, name, q):
    n = len(y)
    if n < 150 or start.month < 6:
        return q

    # Look just beyond the horizon to identify adjacent holidays.
    card = base.CARD[name]
    days = card['days']
    dates = [start.date() + dt.timedelta(i) for i in range(-n, H+3)]
    t = np.arange(-n, H+3)
    future = slice(n, n+H)
    w = (start.weekday() + t) % 7
    md = np.array([d.month*100 + d.day for d in dates])
    off = np.array([d in days and (days[d][0].max() > .4 or days[d][1] < -.05)
                    for d in dates])
    holiday = np.array([d in days and days[d][0][6] > .5 for d in dates])
    long_weekend = np.zeros(len(w), bool)
    for a in np.flatnonzero(holiday & (w < 5)):
        sat = a - w[a] + (5 if w[a] >= 3 else -2)
        if w[a] != 2 and sat >= 0:
            long_weekend[sat:sat+2] = True
    winter = (md >= 1223) | (md <= 107)
    summer = (md >= 615) & (md < 915)
    pre = np.roll(holiday, -1) & (w < 5) & ~(off | winter)
    special = off | long_weekend | winter | pre

    # Robust log levels. Pool recent changes within weekdays and weekends.
    good = np.isfinite(y) & (y > 0)
    log = np.log(np.where(good, y, 1.))
    normal = good & ~special[:n]
    ordinary = normal & ~summer[:n]
    W = w[:n]
    med = np.median
    if np.min(np.bincount(W[ordinary], minlength=7)) < 4:
        return q

    def profile(end):
        return np.array([med(log[ordinary & (W == i) & (t[:n] < end)][-12:])
                         for i in range(7)])

    level = profile(0)
    err = log - level[W]
    for weekend in (False, True):
        ix = ordinary & ((W >= 5) == weekend)
        delta = med(err[ix][-(5 if weekend else 14):])
        for i in (range(5, 7) if weekend else range(5)):
            level[i] += (2*delta + med(err[ordinary & (W == i)][-5:])) / 3
    r = log - level[W]
    f = level[w[future]].copy()

    # Compare the same weeks of summer to each year's spring profile.
    if summer[future].any() and n > 450:
        z = log - profile(-364)[W]
        ix = normal[364:] & normal[:-364] & summer[364:n]
        diff = (r[364:] - z[:-364])[ix][-28:]
        adj = .7*np.clip(med(diff), -.12, .12) if len(diff) > 7 else 0
        prior = card['months']
        for j in np.flatnonzero(summer[future]):
            k = n + j - 364
            dist = abs(np.arange(n) - k)
            a = med(z[normal & (dist <= 3)])
            b = med(z[normal & (dist <= 7) & ((W >= 5) == (W[k] >= 5))])
            c = med(z[normal & (dist <= 14) & (W == W[k])])
            center = prior[dates[n+j].month-1] - med(prior[2:6])
            change = np.clip((a+2*b+c)/4, center-.12, center+.12)
            f[j] += min(.02, change + adj)

    # Learn special-day ratios against ordinary days near each event.
    def effect(mask, prior, sunday=False, k=1):
        samples = []
        for a in np.flatnonzero(good & mask[:n]):
            idx = np.flatnonzero(ordinary & (W == (6 if sunday else W[a])))
            near = idx[np.argsort(abs(idx-a))[:8]]
            samples.append(log[a] - med(log[near]))
        count = len(samples)
        if not count:
            return prior
        return prior + count/(count+k)*np.clip(med(samples)-prior, -.15, .15)

    eve = (md == 1224) | (md == 1231)
    feast = (md == 1225) | (md == 101)
    regular = holiday & ~winter & ~summer & (md >= 501) & (md != 515) & (w < 5)
    h = effect(regular & (md >= 1001), effect(regular, -.06, True), True)
    before = effect(pre & (md >= 501) & ~summer, .03)
    bridge = effect(long_weekend & ~(off | winter) & (md >= 1001), -.1)

    # Allow a modest repeat of last year's pre-Christmas shopping pattern.
    past = (t[:n] < -300) & ordinary
    fall = past & (md[:n] >= 915) & (md[:n] < 1120)
    if (md[future] >= 1120).any() and np.unique(W[fall]).size == 7:
        baseline = np.array([med(log[fall & (W == i)]) for i in range(7)])
        z = log - baseline[W]
        for weekend in (False, True):
            season = ((w >= 5) == weekend) & (md >= (1120 if weekend else 1210))
            ix = past & season[:n]
            if ix.sum() >= 3:
                f[(season & ~special)[future]] += .5*np.clip(med(z[ix]), -.1, .1)

    for j in range(H):
        i = n+j
        if eve[i]:
            f[j] = level[6] + effect(eve, (level[5]-level[6])/2, True)
        elif feast[i]:
            f[j] = level[6] + effect(feast, h, True)
        elif holiday[i]:
            if summer[i]:
                f[j] += level[6] - level[w[i]] + h
            elif w[i] >= 5:
                prior = h if long_weekend[i] else 0
                f[j] = level[6] + effect(holiday & (w >= 5), prior, True, 3)
            else:
                f[j] = level[6] + h
        elif winter[i]:
            mask = winter & ~(holiday | eve) & ((w >= 5) == (w[i] >= 5))
            f[j] += effect(mask, days.get(dates[i], (0, -.1))[1], k=4)
        elif long_weekend[i] and not summer[i]:
            f[j] += bridge
        elif off[i]:
            f[j] += days[dates[i]][1]
        elif pre[i]:
            f[j] += before

    # Empirical residual quantiles retain asymmetry and weekend dispersion.
    def spread(ix):
        a = np.quantile(r[ix][-100:], np.arange(1, 10)/10)
        return a - a[4]

    pooled = spread(ordinary)
    bands = [.7*spread(ordinary & ((W >= 5) == b)) + .3*pooled
             for b in (False, True)]
    s = np.array(bands)[(w[future] >= 5).astype(int)].T
    s *= 1 + .5*special[future] + .3*summer[future]
    pred = np.exp(f+s)
    noise = np.quantile(abs(r[ordinary][-42:]), .8)
    mix = np.clip(4*(noise-.075), .1, .6)
    return np.where(md[future] < 601, q, (1-mix)*pred + mix*q)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        p = model(np.asarray(y, float), H, start, name, q)
        if p.shape == (9, H) and np.isfinite(p).all():
            return np.maximum(0, np.sort(p, axis=0))
    except Exception:
        pass
    return q
