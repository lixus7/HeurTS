"""爱尔兰水文站水位。河站：退水曲线 + 从历史里抽来水，跟 base 对半掺；潮位站：带低水底的调和分析，跟 base 对半掺。出错退回 base。"""
import numpy as np, base
Q = np.arange(1, 10)/10
TIDAL = {'20020', '30061', '40060'}      # 斯基伯林、沃尔夫托恩桥、马林角：受潮汐支配
W_RIVER, W_TIDE = .5, .5
CON = [(28.9841042, 1.), (30., .4), (28.4397295, .2), (30.0821373, .11), (29.5284789, .04), (27.9682084, .04), (28.5125831, .04), (27.8953548, .03), (29.9589333, .03),
       (15.0410686, .1), (13.9430356, .08), (14.9589314, .03), (13.3986609, .02), (57.9682084, .1), (58.9841042, .07), (57.4238337, .04), (60., .02), (86.9523127, .03), (87.9682084, .03), (86.4079380, .02)]


def fill(y):
    y = np.asarray(y, float); g = np.isfinite(y)
    return np.interp(np.arange(len(y)), np.flatnonzero(g), y[g])


def recess(x, k=4, nb=12, up=1.):
    """水位越高退得越快：从正在退的时段里，按水位分档取每步降幅的中位数；比见过的退水段还高时，按离底高度的比例往上推"""
    d = (x[k:]-x[:-k])/k; l = x[:-k]; f = d <= 0
    if f.sum() < 50: return lambda v: 0*v
    a, b = l[f], -d[f]; e = np.unique(np.quantile(a, np.linspace(0, 1, nb+1))); L = []; G = []
    for i in range(len(e)-1):
        s = (a >= e[i]) & (a <= e[i+1])
        if s.sum() >= 8: L.append(np.median(a[s])); G.append(np.median(b[s]))
    L = np.r_[x.min(), L]; G = np.r_[0, np.maximum.accumulate(G)]
    top = max(L[-1]-L[0], 1e-9); return lambda v: np.interp(v, L, G)*np.maximum((v-L[0])/top, 1.)**up


def river(y, H, N=300, k=4, block=48, tau=4., half=336, up=1.):
    """逐小时模拟 N 条路径：沿退水曲线往下走，加上从历史里整段（两天）抽来的来水，近期多抽"""
    x = fill(y)[-96*90:]; n = len(x)//k*k; h = x[-n:].reshape(-1, k).mean(1); g = recess(x, k, up=up); fl = x.min()
    G = lambda v: np.minimum(g(v)*k, np.maximum(v-fl, 0))
    u = np.diff(h)+G(h[:-1]); M = -(-H//k); R = np.random.default_rng(0); nb = -(-M//block)+1
    st = np.arange(0, len(u)-block+1); w = .5**((len(u)-block-st)/half); w /= w.sum()
    s = np.concatenate([u[R.choice(st, N, p=w)[:, None]+np.arange(block)] for _ in range(nb)], 1)
    o = R.integers(0, block, N); s = np.stack([s[i, o[i]:o[i]+M] for i in range(N)]); i = np.arange(M)
    s = s*(1-np.exp(-(i+1)/6.))+np.mean(u[-3:])*np.exp(-i/tau)
    v = np.full(N, x[-1]); P = np.zeros((N, M))
    for t in range(M): v = np.maximum(v-G(v)+s[:, t], fl); P[:, t] = v
    q = np.quantile(P, Q, 0); t = np.arange(1, H+1)/k
    return np.stack([np.interp(t, np.arange(M+1), np.r_[x[-1], r]) for r in q])


def tide(y, H, lam=.003, it=12, rd=2.):
    """潮汐调和分析；低潮被河水或河床托住的那些点只当上限用，预测时再托回来"""
    x = fill(y)[-96*60:]; n = len(x); w = np.array([c[0] for c in CON])*np.pi/180/4; a = np.array([c[1] for c in CON]); t = np.arange(n+H)-n; M = np.outer(t, w)
    A = np.c_[np.cos(M)*a, np.sin(M)*a]; s = np.arange(0, n, 2); z = x[s]; k = 26
    lo = np.lib.stride_tricks.sliding_window_view(np.pad(x, (k, k), 'edge'), 2*k+1).min(1)
    lo = np.convolve(np.pad(lo, (k, k), 'edge'), np.ones(2*k+1)/(2*k+1), 'valid')
    B = np.c_[A[s], np.ones(len(s))]; at = z < lo[s]+.12*np.ptp(x); R = np.diag(np.r_[np.full(2*len(CON), lam*len(s)), 0]); goal = z.copy(); r = np.ones(len(s))
    for _ in range(it):
        b = np.linalg.solve((B*r[:, None]).T@B+R, (B*r[:, None]).T@goal); p = B@b; goal = np.where(at & (p < z), p, z)
        e = np.abs(goal-p); r = 1/np.maximum(e, 1.5*np.median(e[~at])+1e-9); r = r/r.mean()
    T = np.c_[A, np.ones(len(A))]@b; h = np.arange(1, H+1)/96
    L0 = np.quantile(x[-100:], .04); L = L0+(np.median(lo)-L0)*(1-np.exp(-h/6))
    res = x-np.maximum(T[:n], lo); r0 = np.median(res[-52:]); m0 = np.median(res[-960:]); med = m0+(r0-m0)*np.exp(-h/rd)
    g = np.quantile(res-np.median(res), Q); return np.sort(np.maximum(T[n:], L)+med+g[:, None]*np.sqrt(1-np.exp(-2*(h+.1)/rd)), 0)


def predict(y, H, m, freq, start, name):
    b = np.sort(np.asarray(base.base(y, H, m, freq, start, name), float), 0)
    try:
        y = np.asarray(y, float); v = y[np.isfinite(y)]
        if len(v) < 960 or np.ptp(v[-960:]) == 0: return b          # 太短，或者十天读数不动（坏表）
        with np.errstate(all='ignore'):
            w = W_TIDE if name in TIDAL else W_RIVER; a = (tide if name in TIDAL else river)(y, H)
            c = np.maximum(b, v.min()-.03*np.ptp(v))                # 冬天的河不会比秋天最枯时还低多少
            q = np.sort(w*a+(1-w)*c, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
