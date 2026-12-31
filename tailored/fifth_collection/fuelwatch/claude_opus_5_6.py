"""fuelwatch：base 与“过去每个周末之后七天怎么走”的经验分布按步混合，前三天落到最后一天的价格尾数上。"""
import numpy as np
import base

Q = np.arange(1, 10)/10
HALF = 8.                                          # 旧的一周每隔几周权重减半
DRIFT = .5                                         # 过去平均每周的涨跌只留一半
MIX = np.array([.8, .7, .5, .2, .2, .2, .2])       # 第 1..7 步经验分布的份额；周三以后主要看整体涨跌，少动
SNAP = 3                                           # 前几步落到最后一天的尾数


def _wq(v, w):
    o = np.argsort(v, kind='stable'); v = v[o]; w = w[o]
    return np.interp(Q, (np.cumsum(w)-w/2)/w.sum(), v)


def _paths(y, H):
    """过去每个与起点同星期的日子：之后 H 天相对那天的变化（按行），以及权重"""
    n = len(y); D = []; W = []
    for k in range(int(np.ceil(H/7)), (n-1)//7+1):
        a = n-1-7*k; d = y[a+1:a+1+H]-y[a]
        if len(d) == H and np.isfinite(d).all(): D.append(d); W.append(.5**(k/HALF))
    return np.array(D), np.array(W)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        if not np.isfinite(y[-1]): return b                          # 起点前一天缺数，锚点没了
        D, W = _paths(y, H)
        if len(D) < 5: return b
        r = np.arange(1, H+1)/7; drift = (D[:, -1]*W).sum()/W.sum()*7/H
        S = D-(1-DRIFT)*drift*r
        S[:, 0] = D[:, 0]                                            # 第一天几乎都是不动，不扣漂移
        e = y[-1]+np.array([_wq(S[:, h], W) for h in range(H)]).T
        w = MIX[np.minimum(np.arange(H), len(MIX)-1)]; q = (1-w)*b+w*e
        q[:, :SNAP] = np.round(q[:, :SNAP]-y[-1])+y[-1]              # 整分地变，尾数跟最后一天；“不动”正好落在原价
        q = np.sort(q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
