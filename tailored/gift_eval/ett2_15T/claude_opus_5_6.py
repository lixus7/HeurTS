"""ett2/15T：先调 base，只在三处有把握的地方改，其余原样交 base。
一、油温：春天到初夏气温升得比年历写的快，每天多加一点。
二、高压无功：电容器投切，读数不是零就是常待的那一档，中位数该落在档上，不该落在两档中间。
三、低压侧两条：几档之间来回跳，跳回近期常待的那几档。
二、三都往“近一两周同一时刻的真实分布”靠；水平刚变过（近期分布已经过时）就不靠。"""
import numpy as np
from base import base
Q = np.arange(1, 10)/10
W = .5          # 听近期分布的几成
WARM = .1       # 四月下旬油温在年历之外每天再升多少度，到夏至前后渐弱，秋冬不加
WIN = 12        # 同一时刻前后各取 3 小时


def recent(y, H, days, m):
    """最近 days 天，每个时刻前后 WIN 格的分位数"""
    x = y[-days*m:].reshape(days, m); X = np.concatenate([np.roll(x, j, 1) for j in range(-WIN, WIN+1)])
    return np.nanquantile(X, Q, axis=0)[:, np.arange(H) % m]


def steady(y, m):
    """近两周水平稳不稳：1 稳，0 刚变过。前后两周比，最近三天跟再前四天比，差多少个标准差"""
    f = lambda a, b: abs(np.nanmean(a)-np.nanmean(b))/(.5*(np.nanstd(a)+np.nanstd(b))+1e-9)
    d = max(f(y[-7*m:], y[-14*m:-7*m]), f(y[-3*m:], y[-7*m:-3*m])); return float(np.clip(2-2*d, 0, 1))


def predict(y, H, m, freq, start, name):
    b = base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); h = np.arange(1, H+1)/m
        if name == 'oil temperature':
            q = b+WARM*max(np.sin(2*np.pi*(start.timetuple().tm_yday-20)/365.25), 0)*h
        elif name == 'high useless load' or name[:3] == 'low':
            if len(y) < 14*m or np.isfinite(y[-14*m:]).mean() < .8: return b
            g = steady(y, m)
            if not g > 0: return b
            r = 1. if name[:3] == 'low' else np.clip((h-.5)/1.5, 0, 1)       # 高压无功头半天全听 base
            q = b+W*g*r*((recent(y, H, 7, m)+recent(y, H, 14, m))/2-b)
        else: return b
        q = np.sort(q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
