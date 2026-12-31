"""巴黎郊区一户人家的小时用电：作息形状 × 季节 × 学校假期 × 当前水平，再跟 base 混合。"""
import datetime as dt
import numpy as np
import base

# 一天分 11 档：0 | 1-6 | 7 | 8-9 | 10-11 | 12-13 | 14-15 | 16-17 | 18-19 | 20-22 | 23 点（下面是每个钟点属于哪一档）
SLOT = np.array([int(c, 16) for c in '011111123344556677889 99a'.replace(' ', '')])
# 有人在家、季节取平均时的千瓦数，从历史的逐时平均和中位数读出来，取到 0.05
WORK = [.75, .45, 1.0, 1.9, 1.5, 1.2, .9, .7, .95, 1.9, 1.45]
REST = [1.1, .6, .6, 1.2, 1.45, 1.6, 1.6, 1.35, 1.65, 2.1, 1.6]
WINTER = .3       # 冬夏起伏
SUMMER = .75      # 七八月常不在家
HOLIDAY = .85     # 学校放假的两周
SUNDAY = .25      # 周日比周六：7-9 点低、凌晨（周六夜里）高，各偏离周末平均这么多
AWAY = .45        # 日均低于这个数，当作家里没人，不拿来估水平
PRIOR = 20        # 上面这张表顶多少天的历史
MIX = .7          # 本模型占的份量

# 巴黎（C 区）学校假期，日历事实：起、止
D = dt.date
VACATION = [(D(2008, 10, 25), D(2008, 11, 5)), (D(2008, 12, 20), D(2009, 1, 4)), (D(2009, 2, 14), D(2009, 3, 1)),
            (D(2009, 4, 11), D(2009, 4, 26)), (D(2009, 10, 24), D(2009, 11, 4)), (D(2009, 12, 19), D(2010, 1, 3)),
            (D(2010, 2, 20), D(2010, 3, 7)), (D(2010, 4, 17), D(2010, 5, 2)), (D(2010, 10, 23), D(2010, 11, 3)),
            (D(2010, 12, 18), D(2011, 1, 2))]


def day_curve(d):
    """某一天 24 个钟点的期望用电（水平为 1 时）。"""
    wd = d.weekday()
    s = np.array(REST if wd > 4 else WORK)[SLOT]
    if wd > 4:
        sign = 1 if wd == 6 else -1
        s[7:10] *= 1 - sign * SUNDAY
        s[:7] *= 1 + sign * SUNDAY
    f = 1 + WINTER * np.cos(2 * np.pi * d.timetuple().tm_yday / 365.25)
    if d.month in (7, 8):
        f *= SUMMER
    elif any(a <= d <= b for a, b in VACATION):
        f *= HOLIDAY
    return s * f


def curve(start, a, n):
    """从 start+a 小时起 n 个小时的期望用电。"""
    t = start + dt.timedelta(hours=a)
    days = (t.hour + n) // 24 + 1
    c = np.concatenate([day_curve(t.date() + dt.timedelta(days=i)) for i in range(days)])
    return c[t.hour:t.hour + n]


def model(y, H, start):
    n = len(y) // 24 * 24
    y = y[len(y) - n:]
    p = curve(start, -n, n)
    home = np.repeat(y.reshape(-1, 24).mean(1) > AWAY, 24)
    extra = PRIOR * 24 * p.mean()
    level = (y[home].sum() + extra) / (p[home].sum() + extra)
    return level * curve(start, 0, H)


def predict(y, H, m, freq, start, name):
    q = np.sort(np.asarray(base.base(y, H, m, freq, start, name), float), 0)
    try:
        y = np.asarray(y, float)
        new = MIX * model(y, H, start) + (1 - MIX) * q.mean(0)
        out = np.maximum(q, y.min())              # 用电不会是负的，base 的低分位数有时会
        out *= new / out.mean(0)                  # 整组按比例挪，均值正好落在 new
        if out.shape == (9, H) and np.isfinite(out).all() and out.min() >= 0:
            return out
    except Exception:
        pass
    return q
