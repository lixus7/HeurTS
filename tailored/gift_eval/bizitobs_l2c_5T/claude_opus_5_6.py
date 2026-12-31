"""L2C 流程监控。dim1-6 是最近 12 小时（144 步）的滚动计数；dim0 是周日零点起算的累计平均。
dim1-6：由历史还原每 5 分钟的到达量。窗口里已有的何时离开是已知的，只需预测新到达（看前四周同一时刻的到达）。"""
import numpy as np, base
Q = np.arange(1, 10)/10
W, L, MON, SAT = 2016, 144, 288, 1728  # 一周、窗口、周一零点、周六零点（从周日零点数起的步数）
DEC = 0.8                              # 每早一周，权重打的折

def wq(x, w):
    """x、w: (样本, H)，按列取加权分位数，相邻样本之间线性内插"""
    i = np.argsort(x, 0); x = np.take_along_axis(x, i, 0); w = np.take_along_axis(w, i, 0)
    c = np.cumsum(w, 0); c = (c-w/2)/c[-1]; o = []
    g = lambda z, k: np.take_along_axis(z, k, 0)[0]
    for q in Q:
        k = np.clip((c < q).sum(0), 1, len(c)-1)[None]
        c0, c1, x0, x1 = g(c, k-1), g(c, k), g(x, k-1), g(x, k)
        o.append(x0+(x1-x0)*np.clip((q-c0)/np.maximum(c1-c0, 1e-12), 0, 1))
    return np.array(o)

def arrivals(y):
    """滚动和的反演：到达 = 变化 + 12 小时前的到达；从一个空窗口（y=0）向两边递推"""
    k = np.nonzero(y == 0)[0][0]; d = np.diff(y, prepend=y[0]); a = np.zeros(len(y))
    for i in range(k+1, len(y), L):
        j = np.arange(i, min(i+L, len(y))); a[j] = d[j]+np.where(j-L > k, a[np.maximum(j-L, 0)], 0)
    for i in range(k, L-1, -1): a[i-L] = a[i]-d[i]
    if not a.min() > -.5: raise ValueError('不是滚动计数')
    return a

def count(y, h, w0):
    n = len(y); a = arrivals(y); C = np.r_[0, np.cumsum(a)]      # C[i] = 前 i 步的到达总数
    e = n+h; s = np.maximum(e-L, n)                              # 新到达落在 [s, e)
    R = np.where(h < L, C[n]-C[np.minimum(e-L, n)], 0.)          # 现有的到那时还剩多少
    lim = np.minimum(36+h//2, L)                                 # 同一时刻前后错开取样，越远错得越宽
    for p in (s, e):                                             # 错开时不跨过周一零点、周六零点
        q = (p-n+w0) % W; b = np.minimum(q-MON, SAT-q); lim = np.where(b > 0, np.minimum(lim, b), lim)
    k = np.nonzero(a)[0]; k = max(k[-1]+1 if len(k) else 0, n-288)
    gap = np.mean([C[n-j*W]-C[k-j*W] for j in range(1, 5) if k >= j*W])
    f = np.minimum(h/48, 1) if gap > 4 else 1.                   # 停摆（这段平时该来 4 个以上却没来）：近端压低
    X, G = [], []
    for j in range(1, 5):
        for u in np.linspace(-1, 1, 13):
            o = np.round(u*lim).astype(int)-j*W; A, B = s+o, e+o; ok = (A >= 0) & (B <= n)
            X.append(np.where(ok, C[np.clip(B, 0, n)]-C[np.clip(A, 0, n)], 0)*f)
            G.append(ok*(1-.5*abs(u))*DEC**(j-1)+1e-9)
    return R+wq(np.array(X, float), np.array(G))

def mean0(y, h, w0):
    """累计平均：现在比前几周高低多少，会随本周样本增多而摊薄；周日零点归零"""
    n = len(y); h = h-1; p = w0+h; X, G = [], []
    N = lambda k: np.interp(k, [288, 576, 864, 1152, 1440, 1728], [0, .05, .22, .45, .75, 1])+1e-3   # 一周里样本攒到几成
    r = np.where(p < W, N(w0-1)/N(p % W), 0.) if w0 else 0.*h
    for j in range(1, 5):
        i = n+h-j*W; b = n-1-j*W
        if b < 0: continue
        for u in (-1, 0, 1):
            t = np.where((p % W > 432) & (p % W < W-36), u*36, 0)
            X.append(y[np.clip(i+t, 0, n-1)]+r*(y[-1]-y[b])); G.append(np.full(len(h), (2.-abs(u))*DEC**(j-1)))
    return wq(np.array(X), np.array(G))

def predict(y, H, m, freq, start, name):
    try:
        z = np.asarray(y, float); g = np.isfinite(z)
        if not g.all(): z = z[np.maximum.accumulate(np.where(g, np.arange(len(z)), np.argmax(g)))]
        w0 = (start.weekday()+1) % 7*288+start.hour*12+start.minute//5
        q = (mean0 if name.endswith('dim0') else count)(z, np.arange(1, H+1), w0)
        if q.shape == (9, H) and np.isfinite(q).all(): return np.sort(np.maximum(q, 0), 0)
    except Exception: pass
    return np.sort(base.base(y, H, m, freq, start, name), 0)
