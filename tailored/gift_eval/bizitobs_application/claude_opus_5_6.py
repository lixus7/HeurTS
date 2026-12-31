"""压测脉冲每 360 步（一小时）一轮。找出最近一次换挡，只把换挡以后的历史喂给 base；
再把换挡以后的各轮叠成模板，加上会慢慢消掉的近期偏差，两份对半掺。认不清档位就直接交 base。"""
import numpy as np, base
O = dict(K=14, a=.7, tau=38., pw=1.3, phi=.5, sm=8, w=.5, wd=1.1, win=12, kk=90, lev=.04, top=.1)
QS = np.arange(1, 10)/10

def smooth(x, k):                       # 首尾相接的滑动平均
    z = np.concatenate([x[-k:], x, x[:k]]); return np.convolve(z, np.ones(2*k+1)/(2*k+1), 'valid')

def regime(y, m):                       # 从起点往回数，有几整轮跟最近一轮同一个档位；换过挡的话再丢掉最老一轮（可能跨着换挡）
    K = len(y)//m; C = y[len(y)-K*m:].reshape(K, m)[::-1]          # 0 是最近一轮
    v = np.median(C, 1); lo, hi = np.percentile(C, [3, 97], axis=1); amp = hi[0]-lo[0]
    ok = (np.abs(v-v[0]) < O['lev']*amp) & (np.abs(lo-lo[0]) < O['top']*amp) & (np.abs(hi-hi[0]) < O['top']*amp)
    k = 1
    while k < K and (ok[k] or k+1 < K and ok[k+1]): k += 1         # 单独一轮出格（卡住过）不算换挡
    return (k, False) if k == K else (k-1, True)

def cov(l):                             # 残差的相关：一份慢漂移，一份几步就没的抖动
    l = np.abs(l).astype(float); return O['a']*np.exp(-(l/O['tau'])**O['pw'])+(1-O['a'])*O['phi']**l

def own(y, H, m, k):
    k = min(k, O['K']); C = y[len(y)-k*m:].reshape(k, m)[::-1]
    T = (np.median(C, 0)+np.sort(C, 0)[1:-1].mean(0))/2; amp = np.ptp(T)
    flat = np.abs(T-np.median(T)) < .04*amp; g = smooth(flat.astype(float), O['sm']) > .999
    T = np.where(g, smooth(T, O['sm']), T)                         # 平的地方抹掉样本噪声，坡上不动
    R = C-T; s = np.minimum(np.abs(R), 4*np.median(np.abs(R), 0)+.01*amp)
    s = np.sqrt(smooth(np.mean(s**2, 0), O['win'])*k/(k-1))        # 每个位置的偏差大小
    Z = np.clip(R/s, -4, 4); z = Z[0][-O['kk']:]; n = len(z)
    i = np.arange(n); h = np.arange(n, n+H); G = cov(i[:, None]-i)+1e-6*np.eye(n); c = cov(h[:, None]-i)
    W = np.linalg.solve(G, c.T).T; mu = W@z; sd = np.sqrt(np.clip(1-(W*c).sum(1), .05, 1))
    e = np.quantile(Z, QS); e = (e-e[::-1])/2; p = np.arange(H) % m   # 分位形状取自残差，上下对称
    return T[p]+s[p]*(mu+O['wd']*sd*e[:, None])

def predict(y, H, m, freq, start, name):
    q = None; x = y = np.asarray(y, float)
    try:
        g = np.isfinite(y); f = np.interp(np.arange(len(y)), np.flatnonzero(g), y[g]); k, cut = regime(f, 360)
        if k >= 4:
            q = own(f, H, 360, k)
            if cut: x = y[len(y)-k*360:]
    except Exception: q = None
    if q is None or q.shape != (9, H) or not np.isfinite(q).all(): return base.base(y, H, m, freq, start, name)
    b = base.base(x, H, m, freq, start, name)
    if not np.isfinite(b).all(): b = base.base(y, H, m, freq, start, name)
    return np.sort(O['w']*b+(1-O['w'])*q, 0)
