import numpy as np
import base

Q = np.arange(1, 10) / 10
YEAR = 365.25


def quant(a):
    return np.quantile(a, Q, axis=0)


def oil(a, days, b):
    # 每行 24 小时，从与预测起点相同的时刻开始。
    n = len(a)
    phase = 2 * np.pi * (np.arange(-n, days) + .5) / YEAR
    f = np.column_stack((np.ones_like(phase), np.sin(phase), np.cos(phase)))
    climate = f @ np.linalg.lstsq(f[:n], a.mean(1), rcond=None)[0]
    z = a - climate[:n, None]
    recent = z[-56:]
    shape = recent.mean(0) - recent.mean()
    u = z - z.mean(0)
    # 让日内形状随季节变化，同时保留长历史中同一时刻的误差分布。
    err = (quant(u) + shape + quant(recent - recent.mean())) / 2
    pred = np.tile(err, (1, days)) + climate[n:].repeat(24)

    # 短期用温度偏差、斜率和日内波动做多步岭回归。
    k = min(days, 3)
    s = a.std(1)
    x = np.column_stack((
        u[:, -1], u[:, -1] - u[:, -3], u[:, -4:].mean(1),
        u[:, -10:].mean(1), u[:, :12].mean(1), u.mean(1),
        np.roll(u.mean(1), 1), u.std(1), u[:, -1] - u[:, -2],
        u[:, 12:18].mean(1), u[:, -3:].mean(1) - u[:, -6:-3].mean(1),
        s, np.roll(s, 1)
    ))
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    train = x[1:-k]
    y = np.lib.stride_tricks.sliding_window_view(u[2:].ravel(), k*24)[::24]
    coef = np.linalg.solve(train.T @ train + 10*np.eye(x.shape[1]), train.T @ y)
    short = x[-1] @ coef + quant(y - train @ coef)
    short += np.tile(shape, k) + climate[n:n+k].repeat(24)
    pred[:, :24*k] = .75*short + .25*b[:, :24*k]
    return .85*pred + .15*b


def season(a, days, start):
    # 冬夏两峰，幅度从非停表日估计。只加相对上周的变化。
    n = len(a)
    day = start.timetuple().tm_yday
    c = np.cos(4*np.pi * (day + np.arange(-n, days) - 17) / YEAR)
    good = np.ptp(a, axis=1) > 0
    if good.sum() < 168:
        return 0.
    level = np.median(a[good], axis=1)
    z = np.clip(level, *np.percentile(level, [10, 90]))
    v = c[:n][good]
    amp = np.clip(np.mean((v - v.mean()) * z) / v.var(), 0, .15*np.median(level))
    return amp * (c[n:] - c[n-7:n].mean()).repeat(24)


def low_distribution(a, active):
    # 当前水平附近的日子权重大。无功负荷切换较快，多保留其他状态。
    z = a[-112:]
    level = np.median(z, axis=1)
    scale = np.median(abs(np.diff(z, axis=0))) + 1e-8
    age = np.arange(len(level))[::-1]
    w = np.exp(-age/7 - abs(level - np.median(level[-3:])) / (2*scale))
    broad = (np.ptp(z, axis=1) > 0).astype(float)
    if w.sum() == 0 or broad.sum() == 0:
        return quant(z[-7:])
    f = 1/3 if active else 2/3
    w = (1-f)*w/w.sum() + f*broad/broad.sum()
    ix = np.argsort(z, axis=0)
    values = np.take_along_axis(z, ix, axis=0)
    weights = w[ix]
    cdf = np.cumsum(weights, axis=0) - .5*weights
    return np.array([np.interp(Q, c, v) for c, v in zip(cdf.T, values.T)]).T


def loads(a, days, b, name, start):
    def tile(p):
        return np.tile(p, (1, days))

    active = 'useful' in name
    t = np.arange(24*days) + 1
    z = a[-28:]
    # 分开估计每日水平和各小时相对该水平的偏移。
    level = np.median(z, axis=1)
    profile = np.median((z - level[:, None])[-14:], axis=0)
    r = z - profile
    level = np.median(r, axis=1)
    shape = quant(z - level[:, None])
    now = np.median(r[-1, -6:])
    near = tile(shape) + level[-1] + (now - level[-1])*np.exp(-t/6)
    scale = np.median(abs(np.diff(z, axis=0))) + 1e-8
    jump = (level[-1] - np.median(level[-7:])) / scale
    g = np.exp(-t/36)
    if name.startswith('low'):
        # 刚跳变时降低旧日型的影响，远期再计入多种运行状态。
        p = tile((quant(z[-3:]) + quant(z[-7:])) / 2)
        strength = .5*np.exp(-t/72) / (1 + (jump/2)**2)
        out = b + strength*(g*near + (1-g)*p - b)
        if days > 2:
            prior = tile(low_distribution(a, active))
            out += .5*(1 - np.exp(-t/240))*(prior - out)
        return out

    week = (quant(z[-7:]) + quant(z[-14:])) / 2
    if not active:
        week = (week + quant(z[-3:])) / 2
        if (z[-7:] == 0).mean() > .5 and (z[-1] == 0).mean() > .5:
            return .25*b + .75*tile(week)
    p = near*g + (1-g)*tile(week)
    # 持续整日的上移较少由短时停运造成。
    p += np.clip(jump - 1, 0, 1)*g*(near - p)
    out = (p + b) / 2
    if active and days > 2:
        out += .75*(1-g)*season(a, days, start)
    return out


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)[-8192:]
        good = np.isfinite(x)
        if H % 24 or good.sum() < 168*24:
            return b
        if not good.all():
            x = np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])
        if np.ptp(x[-48:]) == 0:
            return b
        a = x[-(len(x)//24)*24:].reshape(-1, 24)
        if name == 'oil temperature':
            p = oil(a, H//24, b)
        else:
            p = loads(a, H//24, b, name, start)
            # 从无功表的非零读数估计零点附近的空档。
            recent = a[-112:]
            if 'useless' in name and (recent == 0).mean() > .05 and recent.any():
                gap = np.min(abs(recent[recent != 0]))
                p = np.where(abs(p) < gap, 0., p)
        if p.shape == (9, H) and np.isfinite(p).all():
            return np.sort(p, axis=0)
    except Exception:
        pass
    return b
