"""北京/伦敦空气质量日均值：base + 近期经验分位数 + 常识性的季节坡度（臭氧春升、SO2/NO2 春降）+ 春节 NO2 下降。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10) / 10
# 名字 T1..T210 是北京 35 站，每站依次 6 种污染物；T211 以后是伦敦
KIND = ('PM25', 'PM10', 'NO2', 'CO', 'O3', 'SO2')
# 对数年振幅（已打折）、峰值在一年中的第几天：臭氧夏至前后最高，燃烧类冬天最高；颗粒物、CO 不加
SEAS = {'O3': (.42, 165), 'SO2': (.36, 20), 'NO2': (.12, 355)}
MIX = {'O3': .4, 'NO2': .3}       # 近期经验分布的权重，其余 .5
WIN = {'O3': (30,), 'SO2': (30,)}  # 季节性强的只看近 30 天，其余 30 天和 90 天各半


def kind(name):
    i = int(str(name)[1:])
    return KIND[(i - 1) % 6] if 1 <= i <= 210 else 'LON'


def recent(y, w):
    x = y[-w:]
    x = x[np.isfinite(x)]
    return np.quantile(x, Q) if len(x) >= 12 else None


def adjust(y, H, start, name, b):
    k = kind(name)
    e = [r for r in (recent(y, w) for w in WIN.get(k, (30, 90))) if r is not None]
    q = b
    if e:
        u = MIX.get(k, .5) * np.minimum(np.arange(H) / 4, 1)   # 头几天仍信 base
        q = b * (1 - u) + np.mean(e, 0)[:, None] * u
    if k in SEAS:
        a, p = SEAS[k]
        d0 = start.timetuple().tm_yday
        c = lambda d: a * np.cos(2 * np.pi * (d - p) / 365.25)
        q = q * np.exp(c(d0 + np.arange(H)) - c(d0 - np.arange(1, 31)).mean())
    if k == 'NO2':                                             # 2018 年春节假期 2/15-2/21，车流和工地停
        for h in range(H):
            if dt.date(2018, 2, 15) <= (start + dt.timedelta(h)).date() <= dt.date(2018, 2, 21):
                q[:, h] = q[:, h] * .85
    return np.sort(q, 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    b = base.base(y, H, m, freq, start, name)
    try:
        q = adjust(y, H, start, name, b.copy())
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return b
