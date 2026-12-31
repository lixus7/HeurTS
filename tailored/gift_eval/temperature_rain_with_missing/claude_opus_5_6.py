import numpy as np, base
W, WM = .9, .65               # 听气候的份额：天气不持续的站 / 持续的站（北方雨季）
TAU, TM = 25., 10.            # 近期权重的衰减天数：不持续 / 持续
A0, A1 = .08, .4              # 持续性从几到几，由前一种过渡到后一种
DOY, OLD, FLAT = 28., 1.3, .08   # 去年同期的窗宽(天)、权重；全史的底权
LL, RL, TL = 2., 3., 5.       # 头几天多信 base，气候份额按这个天数升上去：不持续 / 持续 / 气温
WT, RHO, RT = .8, .85, 90.    # 气温：年周期模型的份额；距平每天留几成；慢水平的衰减天数
UP = 1.06                     # 上半边略放宽
def wq(v, w, Q):
    # 加权分位数：v 已排序，w (H,n)
    c = np.cumsum(w, 1); c = (c-w/2)/c[:, -1:]
    return np.array([np.interp(Q, c[h], v) for h in range(len(w))]).T
def persist(y):
    # 3~10 天前的水平还管不管用：秩的自相关
    n = len(y); g = np.isfinite(y); x = np.zeros(n); f = y[g]
    u, k = np.unique(f, return_inverse=True); c = np.bincount(k); r = np.cumsum(c)-c/2; x[g] = r[k]-np.mean(r[k])
    s = x@x/g.sum()
    return np.mean([(x[l:]@x[:-l])/max((g[l:] & g[:-l]).sum(), 1) for l in range(3, 11)])/s if s > 0 else 0.
def clim(y, H, tau, old):
    # 历史每天给一个权：近期 + 去年同期 + 全史底子，取加权分位数
    n = len(y); g = np.flatnonzero(np.isfinite(y)); v = y[g]; o = np.argsort(v, kind='stable'); g = g[o]; v = v[o]
    age = n-g[None]; d = (n+np.arange(H)[:, None]-g[None]+182.6) % 365.25-182.6
    a = old*np.exp(-.5*(d/DOY)**2)/(2.5*DOY)*(age > 200)
    return wq(v, a+np.exp(-age/tau)/tau+FLAT/len(g), np.arange(1, 10)/10)
def warm(y):
    # 是不是气温：有负值，或低分位明显离开零；雨量和降雨概率都贴着零
    a, b, c = np.nanquantile(y, [0, .05, .95]); return a < 0 or b > .15*c > 0
def temp(y, H):
    # 气温：年周期(谐波) + 眼下的距平慢慢退回去 + 残差的分位数
    n = len(y); t = np.arange(n+H); g = np.isfinite(y); K = 2
    X = np.stack([np.ones(n+H)]+[f(2*np.pi*k*t/365.25) for k in range(1, K+1) for f in (np.sin, np.cos)], 1)
    R = np.diag([0.]+[5.*k*k for k in range(1, K+1) for _ in (0, 1)]); G = X[:n][g]
    S = X@np.linalg.solve(G.T@G+R, G.T@y[g]); e = (y-S[:n]); h = np.arange(1, H+1)
    age = (n-t[:n])[g]; w = np.exp(-age/6.); a = (w@e[g])/w.sum(); w = np.exp(-age/RT); l = (w@e[g])/w.sum()*n/(n+365.)
    d = np.where(np.abs((n+H/2-t[:n]+182.6) % 365.25-182.6) < 60, 1, 0)[g] == 1
    z = np.quantile(e[g][d] if d.sum() > 60 else e[g], np.arange(1, 10)/10); r = RHO**h
    return S[n:]+l+(a-l)*r+(z-z[4])[:, None]*np.sqrt(1-r*r)
def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if np.isfinite(y).sum() < 60: return q
        if warm(y):
            if len(y) < 380: return q
            w = WT*(1-np.exp(-np.arange(1, H+1)/TL)); r = np.sort((1-w)*q+w*temp(y, H), 0)
            return r if np.isfinite(r).all() else q
        u = np.clip((persist(y)-A0)/(A1-A0), 0, 1); w = W+(WM-W)*u; w = w*(1-np.exp(-np.arange(1, H+1)/(LL+(RL-LL)*u)))
        r = (1-w)*q+w*clim(y, H, TAU+(TM-TAU)*u, OLD); z = r-r[4]; z[5:] *= UP; r = np.sort(np.maximum(r[4]+z, np.nanmin(y)), 0)
        return r if np.isfinite(r).all() else q
    except Exception: return q
