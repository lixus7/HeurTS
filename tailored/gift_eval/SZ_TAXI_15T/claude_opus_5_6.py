"""深圳罗湖出租车车速，15 分钟。
2015-01-11 00:00 起所有道路同时换了口径：均值约减半、噪声更大、日内形状也变了，考试全在新口径里。
所以：只用断点以后的历史；一半是 base，一半是下面的“按钟点的加权经验分位数 + 近期偏离的短记忆”。"""
import datetime as dt
import numpy as np
from scipy.special import ndtr, ndtri
import base

BREAK = dt.datetime(2015, 1, 11)      # 口径改变的时刻
DAY = 96
BW = 3.                               # 钟点核的宽度，单位是步（45 分钟）
FLOOR = .3                            # 其他钟点的底权重，把日内形状往全天分布收
MEMORY = 6.                           # 越旧的日子权重越小，天
AR, PHI = .45, .85                    # 偏离的短记忆：一步相关约 .4，两三个小时内消失
MIX = .5                              # 自己这份的权重
Q = np.arange(1, 10)/10


def clock(z, H, start):
    """按钟点的加权经验分位数；最近 12 小时偏高或偏低，头几步跟着偏"""
    n = len(z); s0 = start.hour*4+start.minute//15; ago = np.arange(n, 0, -1); tod = (s0-ago) % DAY
    ok = np.flatnonzero(np.isfinite(z)); o = ok[np.argsort(z[ok])]; v = z[o]
    d = np.abs(np.arange(DAY)[:, None]-tod); d = np.minimum(d, DAY-d)
    K = np.exp(-.5*(d/BW)**2); W = ((K/K.mean(1, keepdims=True)+FLOOR)*np.exp(-ago/DAY/MEMORY))[:, o]
    C = np.cumsum(W, 1); C = (C-.5*W)/C[:, -1:]                     # 每个钟点一条经验分布
    u = np.zeros(n); u[o] = ndtri(np.clip(C[tod[o], np.arange(len(o))], .005, .995)); m = min(48, n); u = u[-m:]
    i = np.arange(m); S = AR*PHI**np.abs(i[:, None]-i); S[i, i] = 1
    c = AR*PHI**(m-i+np.arange(H)[:, None]); A = np.linalg.solve(S, c.T).T
    p = ndtr(A@u+np.sqrt(np.clip(1-(A*c).sum(1), .05, 1))*ndtri(Q)[:, None])
    return np.stack([np.interp(p[:, h], C[(s0+h) % DAY], v) for h in range(H)], 1)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        k = int((start-BREAK).total_seconds()//900); z = y[-k:] if k > 0 else y[:0]
        if np.isfinite(z).sum() < 3*DAY: raise ValueError('断点以后的历史太短')
        own = clock(z, H, start)
        q = np.sort(MIX*own+(1-MIX)*base.base(z, H, m, freq, start, name), 0)
        q = np.maximum(q, 0)                                        # 车速不会是负的
        if q.shape != (9, H) or not np.isfinite(q).all(): raise ValueError('结果不对')
        return q
    except Exception:
        return base.base(y, H, m, freq, start, name)
