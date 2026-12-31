"""PEMS07：洛杉矶高速流量。两份预测掺起来：
一份是底子原样；另一份先减掉本站自己的一周曲线（从全部 past 算），剩下的偏离交给底子去报，再把曲线加回来。
头两小时几乎只听底子，往后曲线那份慢慢加到六成。"""
import numpy as np
import base

WK, DAY = 2016, 288
HALF = 3.                                 # 曲线里越近的周权重越大，半衰期三周
LONG = 8192                               # 底子最多看这么长
TOP, RISE = .6, 40.                       # 曲线那份的份量：最多六成，约 40 步（三个多小时）爬上去
_C = {}


def first(past, name):
    f = past['first']
    return f[name] if isinstance(f, dict) else f


def slot(t):
    return t.weekday()*DAY+(t.hour*60+t.minute)//5


def grid(x, s, off):
    """把历史排成 周 × 2016 格（周一零点起），缺的和节假日那天填 nan"""
    n = -(-(s+len(x))//WK)*WK
    w = np.full(n, np.nan); w[s:s+len(x)] = x
    w.reshape(-1, DAY)[off] = np.nan
    return w


def holidays(past, names, s, n):
    """全网当天总量比同星期几的中位数差 6% 以上：节假日或大面积故障，不进曲线"""
    T = np.full(-(-(s+n)//WK)*WK, np.nan); T[s:s+n] = 0
    for k in names: T[s:s+n] += past['series'][k]
    d = T.reshape(-1, 7, DAY).sum(2)
    r = d/np.nanmedian(d, 0)
    return (np.abs(r-1) > .06).ravel()


def med(a):
    """按列的中位数，跳过 nan（np.nanmedian 在短轴上太慢）"""
    b = np.sort(a, 0); n = np.isfinite(b).sum(0); c = np.arange(b.shape[1])
    return (b[np.maximum(n-1, 0)//2, c]+b[n//2, c])/2


def curve(w):
    """w (周*2016)：每格各周的稳健平均（离中位数远的周降权，近的周加权），再平滑"""
    W = w.reshape(-1, WK); m = med(W); a = np.abs(W-m)
    s = med(a); s = sum(np.roll(s, j) for j in range(-6, 7))/13
    g = 1/np.maximum(1, a/(2*s+3+.05*m)); g[np.isnan(W)] = 0
    g = g*.5**((len(W)-1-np.arange(len(W)))/HALF)[:, None]
    t = g.sum(0); p = np.where(t > 0, (g*np.nan_to_num(W)).sum(0)/np.maximum(t, 1e-9), np.nan)
    p = np.where(np.isfinite(p), p, np.nanmean(p))
    return sum((4-abs(j))*np.roll(p, j) for j in range(-3, 4))/16


def state(past):
    k = past['key']
    if k not in _C:
        _C.clear(); _C[k] = None          # 只留当前这份；万一算不出来，以后直接退回 base
        S = past['series']; names = list(S); f = first(past, names[0]); n = len(S[names[0]])
        names = [a for a in names if len(S[a]) == n and first(past, a) == f]
        _C[k] = dict(off=holidays(past, names, slot(f), n), P={})
    return _C[k]


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            v = np.asarray(y, float)
            if (v > 0).mean() <= .5: return q                               # 停摆的站：交底子
            Z = state(past); x = np.asarray(past['series'][name], float); f = first(past, name); s = slot(f)
            if name not in Z['P']: Z['P'][name] = curve(grid(x, s, Z['off']))
            p = Z['P'][name]; u = round((start-f).total_seconds()/300)      # 起点是第几格
            if not u-len(v) <= len(x) <= u: return q                        # past 和 y 接不上
            z = np.r_[x[:u-len(v)], v]; t = np.arange(u)[-LONG:]; r = z[t]-p[(s+t) % WK]
            r[np.r_[Z['off'], np.zeros(9, bool)][(s+t)//DAY]] = 0           # 节假日的偏离不当真
            R = np.maximum(base.refined(r, H, m, freq, name)+p[(s+u+np.arange(H)) % WK], 0)
            w = TOP*(1-np.exp(-np.arange(1, H+1)/RISE)); o = np.sort((1-w)*q+w*R, 0)
            if o.shape == q.shape and np.isfinite(o).all(): return o
    except Exception: pass
    return q
