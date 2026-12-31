import datetime as dt
import numpy as np
import base

WEEK = 4*24*7                                             # 数据是一周里每刻钟读数的总和
MONTHS = (.6, .3, -.4, -.8, -.5, .3, 1., 1., 0., -.7, -.5, .3)   # 县城低压用电的一年：七八月空调最高，春秋最低，冬天小高峰
AMP = .10                                                 # 上面 1 个单位相当于一成
LOOK, PULL = 6, .3                                        # 油温：最近 6 周的距平平均，拉过去三成


def curve(v, start, n, H):
    """一年的平滑曲线，历史 n 步加未来 H 步。标签是周四，那一周的中点在三天前"""
    j1 = dt.datetime(start.year, 1, 1)
    d = (start-j1).total_seconds()/86400-3+7.*np.arange(-n, H)
    return base._A._season(np.asarray(v, float), d)


def oil(y, H, m, freq, start, name):
    """换回摄氏度，年历里的季节温差才对得上；再把起点那一周的冷热波动抹掉一部分"""
    n = len(y); q = base.base(y/WEEK, H, m, freq, start, name)
    s = curve(base.CARD[name]['months'], start, n, H); a = (y/WEEK-s[:n])[-LOOK:]
    if np.isfinite(a).any(): q = q+PULL*(s[n:]+np.nanmean(a)-q[4])
    return q*WEEK


def low(y, H, m, freq, start, name):
    """低压有功：一年的起伏比年历写的大。季节只加在预测上、历史里也扣掉，两种做法各算一次取平均"""
    n = len(y); s = AMP*curve(MONTHS, start, n, H)
    p = base.base(y, H, m, freq, start, name)*np.exp(s[n:]-s[n-1])
    return (p+base.base(y*np.exp(-s[:n]), H, m, freq, start, name)*np.exp(s[n:]))/2


def high(y, H, m, freq, start, name):
    """高压、中压有功：同一批用户，同一条季节曲线；中压会到负数，所以按近一季的平均大小往上加"""
    n = len(y); s = AMP*curve(MONTHS, start, n, H)
    return base.base(y, H, m, freq, start, name)+(s[n:]-s[n-1])*np.nanmean(np.abs(y[-13:]))


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    f = {'oil temperature': oil, 'low useful load': low, 'high useful load': high, 'middle useful load': high}.get(name)
    if f is not None:
        try:
            q = np.sort(np.asarray(f(y, H, m, freq, start, name), float), 0)
            if q.shape == (9, H) and np.isfinite(q).all(): return q
        except Exception:
            pass
    return base.base(y, H, m, freq, start, name)
