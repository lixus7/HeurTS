"""Daily pack counts. Fit each item afresh at the forecast origin."""
import numpy as np
import base


def _levels(z, valid, t, dow, start, regular):
    # A smooth annual cycle, plus sharper changes around the summer
    # holidays and Christmas. Friday/Saturday traffic changes in summer.
    day = (t + start.timetuple().tm_yday - 1) % 365.25 + 1
    angle = day[:, None] * (2*np.pi/365.25) * np.arange(1, 5)
    summer = (day >= 160) & (day <= 240)
    august = (day >= 216) & (day <= 235)
    holiday = ((day >= 352) & (day <= 359)) | (day >= 362)
    week = np.eye(7)[dow]
    n = len(z)
    # A linear spline with a penalty on successive level changes.
    drift = np.clip(1 + np.minimum(t[:, None], 0)/100 + np.arange(n//100+1), 0, 1)
    decay, slope, season = (700, .9, .45) if regular else (1500, .6, .35)
    design = np.column_stack([
        np.full(len(t), 30.), week * [.6, .6, .6, .6, 2, 4, 2],
        np.cos(angle)*season, np.sin(angle)*season, summer*.6, august*.7,
        summer & ((dow == 4) | (dow == 5)), (day > 340)*.55,
        holiday*2, drift*slope])
    weights = valid * np.exp(t[:n]/decay)

    def fit(w):
        a = design[:n].T * w
        return design @ np.linalg.solve(a @ design[:n] + 30*np.eye(len(a)), a @ z)

    level = fit(weights)
    window = np.ones(5)
    count = np.maximum(3, np.convolve(valid, window, 'same'))
    # Downweight clusters of high sales when fitting the ordinary level.
    for _ in range(2):
        r = (z - level[:n]) * valid
        avg = np.convolve(r.clip(-1.5, 2.5), window, 'same') / count
        hot = np.clip(2*(avg + .25*r - .85), 0, 1)
        level = fit(weights * (1-hot))
    return level, hot


def _ordinary(x, level, weights, same):
    n = len(x)
    target = level[n:]
    diff = level[:n, None] - target
    weights = weights[:, None] * np.exp(-.5*(diff/.27)**2) * (1+same)
    pm = np.array([np.bincount(x, weights=w) for w in weights.T])
    # Exponential tilting matches the fitted log mean while retaining
    # the empirical mass at zero and the observed integer support.
    vals = np.arange(pm.shape[1])
    log = np.log1p(vals)
    stat = np.sqrt(vals+.25).clip(max=6)
    for _ in range(4):
        pm /= pm.sum(1, keepdims=True)
        mean = pm @ log
        cov = pm @ (log*stat) - mean*(pm @ stat)
        adj = np.clip((target-mean)/(cov+.001), -1, 1)
        pm *= np.exp(adj[:, None] * stat)
    return pm / pm.sum(1, keepdims=True)


def _mixture(x, r, hot, w, dow, pm, same):
    n, H = len(x), len(pm)
    rate = w @ hot / w.sum()
    if rate <= .002:
        return pm
    # A fresh burst is unlikely right after the previous one.
    h = np.arange(1, H+1)
    age = h + np.min(np.where(hot[::-1] > .5, np.arange(n), n))
    prob = np.minimum(rate * np.clip((age-19)/22, 0, 1.1) * np.minimum(h/12, 1), .13)
    prob *= np.clip((age-14)/22, 0, 1)
    idx = np.arange(n)
    recent = np.convolve(hot, np.ones(5), 'same') >= 2
    gap = idx - np.maximum.accumulate(np.where(recent, idx, -1000))
    if gap[-1] > 5:
        a = np.exp(-.5*((gap[:-H]-gap[-1])/10)**2) * w[:-H] * (gap[:-H] > 4)
        future = np.lib.stride_tricks.sliding_window_view(hot[1:], H)
        prob += .6 * (a @ future - prob*a.sum()) / (a.sum()+40)

    hw = (w*hot)[:, None] * (1+3*same)
    high = np.array([np.bincount(x, weights=c) for c in hw.T])
    high /= high.sum(1, keepdims=True)
    # When sales are already high, match both intensity and elapsed
    # duration. Require the full follow-up window to precede the origin.
    obs = np.clip(r-.3, -.4, 2)
    cs = np.r_[0, obs.cumsum()]
    f = np.column_stack([(cs[k:]-cs[:-k])[21-k:] / k**.65
                         for k in (1, 2, 4, 7, 12, 18)])
    strength = np.clip((f[-1, :4].max()-.4)*.8, 0, 1)
    strength *= np.clip((obs[-2:].mean()-.1)*1.25 + max(r[-1]-2, 0), 0, 1)
    if strength > 0:
        ix = np.arange(21, n-H)
        dist = ((f[ix-21]-f[-1])**2).sum(1) + .3*(dow[ix] != dow[n])
        sel = np.argpartition(dist, 16)[:16]
        days = ix[sel, None] + h - 1
        weight = np.exp(-dist[sel] / (.55*dist[sel].max()+.001))
        weight /= weight.sum()
        blend = strength * np.clip((16-h)/4, 0, 1)
        prob += blend * (weight @ hot[days] - prob)
        local = np.array([np.bincount(x[d], weights=weight*hot[d]*(w[d]>0),
                                     minlength=pm.shape[1]) for d in days.T])
        smooth = local.copy()
        smooth[1:] += .5*local[:-1]
        smooth[:-1] += .5*local[1:]
        nearby = (smooth+.2*high) / (.2+smooth.sum(1, keepdims=True))
        high += .7 * blend[:, None] * (nearby-high)
    return pm + prob[:, None]*(high-pm)


def predict(y, H, m, freq, start, name):
    b = None
    history = y
    try:
        # Bound the spline solve even if given a much longer history.
        y = np.asarray(history, float)[-6*366:]
        valid = np.isfinite(y)
        if not valid.any():
            return np.zeros((9, H))
        if np.ptp(y[valid]) == 0:
            return np.full((9, H), y[valid][0])
        if valid.sum() < H+42:
            raise ValueError("Short history")
        x = np.where(valid, y, 0).astype(int)
        median, tail = np.percentile(x[valid], [50, 99])
        regular = tail <= 4*median+6
        t = np.arange(-len(y), H)
        dow = (start.weekday()+t) % 7
        same = dow[:-H, None] == dow[-H:]
        z = np.log1p(x)
        level, hot = _levels(z, valid, t, dow, start, regular)
        w = valid * np.exp(t[:-H]/500)
        pm = _ordinary(x, level, w*(1-hot), same)
        pm = _mixture(x, z-level[:-H], hot, w, dow, pm, same)
        if not np.isfinite(pm).all():
            raise ValueError("Invalid mass")
        q = np.array([np.searchsorted(c, np.arange(1, 10)/10)
                      for c in pm.cumsum(1)], float).T
        if regular:
            b = base.base(history, H, m, freq, start, name)
            q = np.rint(.45*q + .55*b).clip(min=0)
        return q
    except Exception:
        return b if b is not None else base.base(history, H, m, freq, start, name)
