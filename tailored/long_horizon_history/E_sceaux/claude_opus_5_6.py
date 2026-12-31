"""巴黎郊区一户人家的小时用电：从历史现算的一周作息 × 季节 × 假期 × 当前水平，再跟 base 混合。"""
import datetime as dt
import numpy as np
import base

WINTER = .3       # 冬夏起伏
SUMMER = .7       # 七八月常不在家
HOLIDAY = .85     # 学校放假的两周，用电打折
RELAX = .4        # 放假和七八月的平日，作息有几成像周末（法定假日则完全像周末）
AWAY = .45        # 日均低于这个数，当作家里没人，不拿来学作息、估水平
SEASON = 1.       # 学作息时偏重同季节的日子：权重 exp(SEASON*cos(年内相位差))
MEDIAN = .6       # 每个钟点的典型值：中间几个分位数占六成，平均占四成
SHRINK = 12        # 星期几自己的样子向平日（或周末）共同的样子收缩，相当于多少天
PRIOR = 40        # 水平向历史收缩，相当于多少天
HALF = 12         # 估水平时近的日子更重，半衰期（天）
MIX = .8          # 本模型在远处占的份量
NEAR = .3         # 刚开头时让给 base 的份量，按 FADE 小时衰减
FADE = 48
RIDGE = 60        # 每个钟点自己的冬夏起伏向共同的起伏收缩，相当于多少天

# 巴黎（C 区）学校假期和复活节，日历事实
D = dt.date
VACATION = [(D(2008, 10, 25), D(2008, 11, 5)), (D(2008, 12, 20), D(2009, 1, 4)), (D(2009, 2, 14), D(2009, 3, 1)),
            (D(2009, 4, 11), D(2009, 4, 26)), (D(2009, 10, 24), D(2009, 11, 4)), (D(2009, 12, 19), D(2010, 1, 3)),
            (D(2010, 2, 20), D(2010, 3, 7)), (D(2010, 4, 17), D(2010, 5, 2)), (D(2010, 10, 23), D(2010, 11, 3)),
            (D(2010, 12, 18), D(2011, 1, 2))]
EASTER = [D(2008, 3, 23), D(2009, 4, 12), D(2010, 4, 4), D(2011, 4, 24)]
FIXED = {(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)}
PUBLIC = {e + dt.timedelta(k) for e in EASTER for k in (1, 39, 50)}
LEVELS = np.array([.3, .4, .5, .6, .7])
_day, _past = {}, {}


def info(d):
    """一天的：星期几、像周末几成（周末自己记 0）、季节与假期系数、年内相位。"""
    if d not in _day:
        ph = 2 * np.pi * d.timetuple().tm_yday / 365.25
        f, r, wd = 1 + WINTER * np.cos(ph), 0., d.weekday()
        if d.month in (7, 8):
            f, r = f * SUMMER, RELAX
        elif any(a <= d <= b for a, b in VACATION):
            f, r = f * HOLIDAY, RELAX
        if d in PUBLIC or (d.month, d.day) in FIXED:
            r = 1.
        _day[d] = (wd, 0. if wd > 4 else r, f, ph)
    return _day[d]


def table(ds):
    return np.array([info(d) for d in ds]).T


def days(x, first):
    """切成从零点开始的整天：(日期, 天×24)。"""
    a = -first.hour % 24
    n = (len(x) - a) // 24
    d0 = (first + dt.timedelta(hours=a)).date()
    return [d0 + dt.timedelta(i) for i in range(n)], np.asarray(x[a:a + 24 * n], float).reshape(n, 24)


def old_days(past, name):
    k = (past['key'], name)
    if k not in _past:
        for o in [o for o in _past if o[0] != k[0]]:  # 换了新的历史，旧的扔掉
            del _past[o]
        first = past['first']
        ds, Y = days(past['series'][name], first[name] if isinstance(first, dict) else first)
        ok = np.isfinite(Y).all(1)
        _past[k] = np.array(ds)[ok], Y[ok], table(ds)[:, ok]
    return _past[k]


def typical(X, w):
    """每个钟点的加权典型值。"""
    w = w / w.sum()
    i = np.argsort(X, 0)
    c = np.cumsum(w[i], 0) - w[i] / 2
    Z = np.take_along_axis(X, i, 0)
    mid = np.array([np.interp(LEVELS, c[:, h], Z[:, h]).mean() for h in range(24)])
    return MEDIAN * mid + (1 - MEDIAN) * (w @ X)


def week(y, start, name, past):
    """一周七天的作息表 (7,24)，已除掉季节和假期；以及每个钟点额外的冬夏起伏 (24,)。"""
    t0 = start - dt.timedelta(hours=len(y))
    ds, Y, T = old_days(past, name)
    keep = ds < t0.date()                            # 跟最近 720 步重叠的不重复算
    dr, Yr = days(y, t0)
    Y, T = np.vstack([Y[keep], Yr]), np.hstack([T[:, keep], table(dr)])
    wd, relax, f, ph = T
    home = Y.mean(1) > AWAY
    w = np.exp(SEASON * np.cos(ph - info(start.date() + dt.timedelta(15))[3]))
    w = w / w[home].mean()
    X = Y / f[:, None]
    c, Z = np.cos(ph), X[home]                       # 手写起伏之外，每个钟点还剩多少冬夏差别：一个系数的岭回归，前后三小时一起平滑
    c0 = c[home] - c[home].mean()
    three = lambda v: np.roll(v, 1) + v + np.roll(v, -1)
    G = np.clip(three(c0 @ Z / (c0 @ c0 + RIDGE)) / three(Z.mean(0)), -.6, .6)
    X = X / (1 + c[:, None] * G)
    P = np.zeros((7, 24))
    for group in (range(5), (5, 6)):
        g = home & np.isin(wd, group) & (relax == 0)
        common = typical(X[g], w[g])
        for d in group:
            m = g & (wd == d)
            n = w[m].sum()
            P[d] = ((n * typical(X[m], w[m]) if n else 0) + SHRINK * common) / (n + SHRINK)
    return P, G


def curve(PG, t, n):
    """从 t 起 n 个小时的期望用电（水平为 1）。"""
    P, G = PG
    wd, relax, f, ph = table([t.date() + dt.timedelta(i) for i in range((t.hour + n) // 24 + 1)])
    own = P[wd.astype(int)]
    rest = (P[5] + P[6]) / 2
    rest = rest * own.mean(1, keepdims=True) / rest.mean()     # 只换形状，不换总量
    c = ((1 - relax[:, None]) * own + relax[:, None] * rest) * f[:, None] * (1 + np.cos(ph)[:, None] * G)
    return c.ravel()[t.hour:t.hour + n]


def model(y, H, start, name, past):
    y = y[len(y) % 24:]
    n = len(y)
    P = week(y, start, name, past)
    p = curve(P, start - dt.timedelta(hours=n), n)
    w = .5 ** (np.arange(n)[::-1] / 24 / HALF) * np.repeat(y.reshape(-1, 24).mean(1) > AWAY, 24)
    extra = PRIOR * 24 * p.mean()
    return (w @ y + extra) / (w @ p + extra) * curve(P, start, H)


def predict(y, H, m, freq, start, name, past):
    q = np.sort(np.asarray(base.base(y, H, m, freq, start, name), float), 0)
    try:
        y = np.asarray(y, float)
        a = MIX - NEAR * np.exp(-np.arange(H) / FADE)
        new = a * model(y, H, start, name, past) + (1 - a) * q.mean(0)
        out = np.maximum(q, y.min())              # 用电不会是负的，base 的低分位数有时会
        out *= new / out.mean(0)                  # 整组按比例挪，均值正好落在 new
        if out.shape == (9, H) and np.isfinite(out).all() and out.min() >= 0:
            return out
    except Exception:
        pass
    return q
