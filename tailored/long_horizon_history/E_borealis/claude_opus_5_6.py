"""Waterloo 单户用电：base 之上只做一件事——制冷季节。底噪不动，底噪以上的部分按制冷曲线缩放。
降温时缩多少，主要由这户自己算：最近比它不热的那些天高出多少，这高出的部分随制冷曲线退掉；常识只占小头。"""
import datetime as dt
import numpy as np
import base

PEAK, WIDTH = 203., 30.          # 安大略南部制冷需求：7 月下旬最高，6 月中和 9 月初降到四到五成
TAU, FLOOR = 10., .1             # 近期权重（天）；底噪 = 最近 720 步的一成分位
# 名字: (还在升温时的强度, 降温时的常识强度)。升温时多是尖峰，中位数不动，所以弱
COOL = {'homes_000': (0., 0.), 'homes_001': (.5, 1.5), 'homes_002': (.5, 1.5), 'homes_003': (0., 1.5),
        'homes_005': (1., 1.5), 'homes_006': (.5, 1.), 'homes_007': (0., 1.5)}   # 004 与季节无关，直接用 base
OWN = .75                        # 降温时自己历史算出的比例占的份量，其余归常识
MOVED = ('homes_006',)           # 春天没人住，春天的水平不能当参照
MILD, MINDAYS, GAP = .35, 21, .15   # 制冷曲线低于 MILD 算不热；不热的天数、与最近的季节差不够就只用常识
LEAST = .4                       # 季节差的下限：入秋后剩下的季节差很小，不把别的用电当成空调削掉
_C = {}


def cooling(start, hours):
    d = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+hours/24
    return np.exp(-.5*((d-PEAK)/WIDTH)**2)


def spring(past, name):
    """这户不热那些天的(平均用电, 平均制冷季节)；天数不够返回 None。同一份 past 只算一次"""
    if _C.get('key') != past['key']: _C.clear(); _C['key'] = past['key']
    if name not in _C:
        x = np.asarray(past['series'][name], float); c = cooling(past['first'][name], np.arange(len(x)))
        g = (c < MILD) & (x > 0)                                       # 0 是断电或漏记
        _C[name] = (x[g].mean(), c[g].mean()) if g.sum() >= 24*MINDAYS else None
    return _C[name]


def predict(y, H, m, freq, start, name, past):
    b = base.base(y, H, m, freq, start, name)
    if name not in COOL: return b
    try:
        y = np.asarray(y, float); t = np.arange(-len(y), 0); w = np.exp(t/24/TAU); w /= w.sum()
        now = (cooling(start, t)*w).sum(); s = cooling(start, np.arange(H)); f = np.quantile(y, FLOOR)
        up, down = COOL[name]; k = np.where(s > now, up, down); r = (1+k*s)/(1+k*now)
        try: ref = None if name in MOVED else spring(past, name)
        except Exception: ref = None
        if ref is not None and now-ref[1] > GAP:
            high = max((y*w).sum()-f, 1e-6)                            # 最近在底噪以上用多少
            part = np.clip((high-max(ref[0]-f, 0))/high, 0, .9)        # 其中比不热的时候多出来的份额
            own = np.clip(1+part*(s-now)/max(now-ref[1], LEAST), .2, 1)
            r = np.where(s < now, r**(1-OWN)*own**OWN, r)
        q = np.sort(np.maximum(np.where(b > f, f+(b-f)*r, b), min(0., float(y.min()))), 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
