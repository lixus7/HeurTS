"""Bitbrains 虚拟机负载（5 分钟一格）。先调 base，再按这条序列自己的历史分三类修：
① 批处理机：不是满载就是空闲。用“过去跟现在状态像的时刻，h 步后落在哪”的经验分布混进去，并截在满载线。
② 平稳的刻度噪声：一周水平不动、没有日夜规律，中位数直接用一周的分位数。
③ 每天定点跑一次的作业：掺一点前七天同一时刻的分位数。
其余原样交 base。出错退回 base。"""
import numpy as np
import base
Q = np.arange(1, 10)/10
DAY, WEEK = 288, 2016


def fill(y):
    g = np.isfinite(y); return np.interp(np.arange(len(y)), np.flatnonzero(g), y[g])


def seas(c, H, p, k, q=Q):                 # 周期 p、最近 k 轮的同相位分位数
    n = min(len(c)//p, k); z = np.sort(c[len(c)-n*p:].reshape(n, p), 0); t = np.atleast_1d(q)*(n-1); i = t.astype(int); w = (t-i)[:, None]
    return (z[i]*(1-w)+z[np.minimum(i+1, n-1)]*w)[:, np.arange(H) % p]


CAND = ((1, WEEK), (1, DAY), (12, 24), (12, 72), (DAY, 7))   # 一周常数、一天常数、一天小时相位、三天小时相位、七天日相位


def exam(c):                               # 往回退着自考，每种简单办法的平均绝对误差
    A = []
    for k in range(9):
        o = len(c)-DAY-k*149
        if o < WEEK+84: break
        A.append([np.abs(c[o:o+DAY]-seas(c[:o], DAY, p, n, .5)[0]).mean() for p, n in CAND])
    return np.mean(A, 0) if len(A) > 2 else None


def twostate(c):                           # 满载、空闲都常见，而且一待就是一阵
    top = np.quantile(c, .98)
    if top <= 0: return False
    x = c/top; return np.mean(x > .9) > .08 and np.mean(x < .05) > .08 and np.mean(np.abs(np.diff(x))) < .06


def emp(c, H, lev=.1, age=1.5, prev=.2, B=41):
    """过去的时刻按三样打分：水平、在这个状态停了多久、前六小时平均负载。加权数 h 步后各档的频率，取分位数。"""
    top = np.quantile(c, .98); x = np.clip(c/top, 0, 1.02); n = len(x); i = np.arange(n); s = i[:-1]
    st = np.where(x < .05, 0, np.where(x > .9, 2, 1)); a = np.log1p((i-np.maximum.accumulate(np.where(np.r_[True, st[1:] != st[:-1]], i, 0)))/12)
    cs = np.cumsum(np.r_[0, x]); m = (cs[i+1]-cs[np.maximum(i-71, 0)])/np.minimum(i+1, 72)
    W = np.exp(-.5*(((x[s]-x[-1])/lev)**2+((a[s]-a[-1])/age)**2+((m[s]-m[-1])/prev)**2))
    b = np.minimum((x*(B-2)).astype(int), B-1); U = np.unique(b); f = 2**int(np.ceil(np.log2(2*n)))
    G = np.fft.irfft(np.fft.rfft((b == U[:, None]).astype(float), f, axis=1)*np.conj(np.fft.rfft(W, f)), f, axis=1)[:, 1:H+1]
    C = np.cumsum(np.c_[np.zeros(len(U)), np.maximum(G, 0)], 1); h = np.arange(H); r = np.minimum(12, h//3); u = np.minimum(h+r+1, H)
    F = (C[:, u]-C[:, h-r])/(u-h+r)+1e-6*np.bincount(b, minlength=B)[U][:, None]/n; F = np.cumsum(F/F.sum(0), 0)
    v = np.array([np.median(x[b == k]) for k in U]); return np.array([v[np.argmax(F >= p-1e-9, 0)] for p in Q])*top


def fix(q, y, H):
    if np.isfinite(y).sum() < 1000: return q
    c = fill(y); h = np.arange(H)
    if twostate(c):
        top = np.quantile(c, .98); far = .3 if .05 <= c[-1]/top <= .9 else .6   # 停在半路的时刻少，远处少听自己的
        w = np.tile(far+(.75-far)*np.exp(-h/80), (9, 1)); w[4] = .75*np.exp(-h/50)   # 中位数远处还是听 base
        return w*emp(c, H)+(1-w)*np.minimum(q, top)
    e = exam(c)
    if e is None: return q
    z = c[-WEEK:]; k = np.median(z); a = np.sort(np.abs(z-k)); s = a.mean()
    if s <= 0: return q
    drift = np.max(np.abs(np.median(z.reshape(7, DAY), 1)-k))/s
    if drift < .1 and e[0] <= e.min()*(1+1e-9):
        w = .5+.5*np.clip((h-24)/72, 0, 1); return w*seas(c, H, 1, WEEK)+(1-w)*q
    if e[4] < .8*e[:4].min() and a[-WEEK//10:].sum() > .65*a.sum():
        w = .35*np.minimum(h/96, 1); return w*seas(c, H, DAY, 7)+(1-w)*q
    return q


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'): r = np.sort(np.asarray(fix(q.copy(), np.asarray(y, float), H), float), 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else q
    except Exception: return q
