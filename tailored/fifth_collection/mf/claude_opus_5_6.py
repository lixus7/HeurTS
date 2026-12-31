"""法国 24 个气象站的日最高气温。
base 只见过七月以来的历史，长期均值被酷热的夏天抬高，会把偏暖一直延续下去。
这里给它加一个锚：各站的气候常年值 + 会衰减的距平，再与 base 混合。"""
import datetime as dt
import numpy as np
import base

# 每站：年平均日最高气温（1991-2020 常年值，按地点和海拔的常识估计），十一、十二月逐日距平的标准差（℃）
ST = {'01014002': (15.4, 4.2), '05063402': (1.0, 4.3), '07161001': (16.8, 3.7), '11168001': (18.5, 4.2), '15050001': (12.5, 4.7),
      '19164001': (13.5, 4.6), '21527001': (15.0, 3.8), '26056001': (18.0, 3.8), '30003001': (20.3, 2.9), '34032002': (20.5, 3.1),
      '37241001': (17.0, 3.5), '41075003': (16.0, 3.6), '45004001': (16.6, 3.7), '49191001': (17.4, 3.5), '54171001': (15.0, 4.0),
      '58160001': (16.9, 4.0), '63222001': (17.2, 4.6), '66137003': (19.3, 3.6), '70447002': (15.6, 4.1), '73290002': (13.0, 4.1),
      '77239001': (16.2, 3.7), '83044003': (16.5, 3.5), '87009003': (14.6, 4.5), '95690001': (15.6, 3.5)}
AMP = 1.12      # 年历里的季节曲线是多人平均并打过折的，振幅略小于真实常年值
WARM = 1.0      # 近年相对 1991-2020 的增暖
PHI = .65       # 逐日距平的自相关
KEEP = .4       # 最近三周的偏暖/偏冷有多少会留下来
MIX = .8        # 锚的份量，其余给 base
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])


def normal(name, start, a, b):
    c = np.asarray(base.CARD[name]['months'], float)
    t = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(a, b)
    mid = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5]); w = 2*np.pi/365.25
    X = lambda d: np.stack([np.ones_like(d)]+[f(k*w*d) for k in (1, 2, 3) for f in (np.cos, np.sin)], -1)
    return ST[name][0]+AMP*(X(t)@np.linalg.lstsq(X(mid), c, rcond=None)[0])


def anchor(y, H, start, name):
    y = np.asarray(y, float); n = len(y); c = normal(name, start, -n, H); a = y-c[:n]
    r = a[-21:]; r = r[np.isfinite(r)]
    slow = WARM+KEEP*len(r)/21*(r.mean()-WARM) if len(r) else WARM
    g = np.flatnonzero(np.isfinite(a)); h = np.arange(1, H+1)
    p = PHI**(h+n-1-g[-1]) if len(g) else np.zeros(H); last = a[g[-1]] if len(g) else slow
    return c[n:]+slow+p*(last-slow)+Z[:, None]*ST[name][1]*np.sqrt(1-p**2)


def predict(y, H, m, freq, start, name):
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        q = np.sort(MIX*anchor(y, H, start, name)+(1-MIX)*b, 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return b
