"""葡萄牙用户日用电量。先要 base 的预测，再看去年、前年同一段（退 364 天，星期对齐）比当时的近期水平高多少，
base 没画够的部分补上一截。补多少，看这条序列最近五个月里“照去年涨跌”说准了几成。只调一次 base。"""
import numpy as np, base

W = .6                 # 差额补几成
REF = (28, 42, 56)     # “近期水平”取几天，三种平均
K = 5                  # 去年曲线用前后各 5 天平滑
CAP = .7               # 对数改动上限
STEP = .25             # 近两周比参考水平高低超过这么多就开始少信，两倍时完全不改


def _smooth(x):
    c = np.r_[0, np.cumsum(x)]; i = np.arange(len(x)); a = np.maximum(i-K, 0); b = np.minimum(i+K+1, len(x))
    return (c[b]-c[a])/(b-a)


def _shift(z, med, R, w=W):
    """对数改动 (H,)；z 是补齐缺测、从第一个有数的日子开始的历史"""
    n = len(z); H = len(med); e = .02*z[-364:].mean()+1e-9; L = lambda v: np.log(np.maximum(v, 0)+e)
    c = np.r_[0, np.cumsum(z)]; lev = lambda a, b: L((c[b]-c[a])/(b-a))
    p = L(_smooth(np.r_[z[-R:], med])[R:])-lev(n-R, n)                            # base 画的涨跌
    G = []; N = D = 0.; M = 0; U = []
    for j in (1, 2):
        s = n-364*j
        if s-R < 7: break
        G.append(L(_smooth(z[s-R:s+H+K])[R:R+H])-lev(s-R, s)-p); U.append(np.clip((s-60)/150, 0, 1))   # 刚装表的头几个月在爬坡，少信
        for t in range(n-30, n-180, -10):                                         # 近五个月：月涨跌跟那一年像不像
            u = t-364*j
            if u-R < 0: break
            a = lev(t, t+30)-lev(t-R, t); b = lev(u, u+30)-lev(u-R, u); N += a*b; D += b*b; M += 1
    if not G: return np.zeros(H)
    d = np.average(G, axis=0, weights=np.array(U)+1e-9)*max(U)
    if len(G) == 2:                                                               # 两年说法相反：多半是一次性的事，不是季节
        lim = np.where(G[0]*G[1] > 0, 2*np.minimum(np.abs(G[0]), np.abs(G[1])), 0)+.15; d = np.clip(d, -lim, lim)
    w = w*np.clip(2-abs(lev(n-14, n)-lev(n-R, n))/STEP, 0, 1)                      # 刚换了台阶（停用、复用）：参考水平不作数
    k = .05**2*max(M, 15); return np.clip(w*np.clip((N+.8*k)/(D+k), 0, 1.5)*d, -CAP, CAP)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            y = np.asarray(y, float); g = np.flatnonzero(np.isfinite(y))
            if len(g) < 430 or y[g].min() < 0: return q
            z = np.interp(np.arange(g[0], len(y)), g, y[g]); med = np.maximum(q[4], 0)
            r = np.sort(q*np.exp(np.mean([_shift(z, med, R) for R in REF], 0)), 0)
        return r if r.shape == q.shape and np.isfinite(r).all() else q
    except Exception:
        return q
