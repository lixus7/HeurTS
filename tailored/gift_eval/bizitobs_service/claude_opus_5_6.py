"""示范网店的服务监控，十秒一格。每个读数都是最近十分钟（60 格）的滑动统计，每小时 28 分到 48 分有一次定时的脉冲。
自己的模型 = 小时形状（脉冲以外收成一条平线）+ 残差的高斯过程（60 格三角核，由历史自相关现算），再跟 base 按提前量混合。"""
import numpy as np, base
from scipy.optimize import nnls
from scipy.stats import norm
Q = np.arange(1, 10)/10
W = 60                      # 滑窗长度（格）
A, B = 160, 294             # 脉冲在一小时里的位置（格，含滑窗拖尾）
KMAX, TAU = 12, 8.          # 最多看 12 个小时，越近越重
FLAT = .9                   # 脉冲以外往平线收多少
BREAK = 6.                  # 整小时均值跳了几倍标准差算换了水平
N = 130                     # 高斯过程看多少格
LEAD, SHARE = [0, 20, 60, 120], [.2, .5, .6, .85]    # 提前量 → 自己那份的比重


def wmed(X, w):             # 按列加权中位数（线性插值）
    o = X.argsort(0); x = np.take_along_axis(X, o, 0); c = w[o]; c = (c.cumsum(0)-c/2)/w.sum()
    k = np.clip((c < .5).sum(0), 1, len(X)-1); j = np.arange(X.shape[1]); a, b = c[k-1, j], c[k, j]
    f = np.clip((.5-a)/(b-a), 0, 1); return x[k-1, j]*(1-f)+x[k, j]*f


def recent(Z):              # 水平换过，就丢掉换之前的那些小时
    a = Z.mean(1); K = len(a); best, cut = BREAK, 0
    for c in range(1, K-2):
        l, r = a[:c], a[c:]; e = np.sqrt((((l-l.mean())**2).sum()+((r-r.mean())**2).sum())/K)+1e-12
        if abs(l.mean()-r.mean())/e > best: best, cut = abs(l.mean()-r.mean())/e, c
    return Z[min(cut+1, K-2):] if cut else Z


def own(y, H, m, phase):
    n = len(y); K = min(KMAX, n//m); Z = recent(y[n-K*m:].reshape(K, m)); K = len(Z); w = np.exp(-np.arange(K)[::-1]/TAU)
    p = (np.arange(m)+phase) % m; fl = (p < A) | (p >= B)
    med = wmed(Z, w); med[fl] += FLAT*(med[fl].mean()-med[fl]); R = Z-med
    s = wmed(np.abs(R), w); s = np.convolve(np.r_[s[-10:], s, s[:10]], np.ones(21)/21, 'valid'); s[fl] = s[fl].mean()
    s = np.maximum(s, .5*np.median(s))+1e-12; r = R.ravel(); S = np.tile(s, K)
    u = np.clip(r/S, -5, 5); L = np.arange(m+1); ac = np.fft.irfft(np.abs(np.fft.rfft(u, 2*len(u)))**2)[:m+1]/(len(u)-L)
    k = np.arange(N+H+m+1.); ker = np.stack([np.maximum(0, 1-k/W), np.exp(-k/(W/3)), (k == 0)*1.], -1)
    c = nnls(ker[:m+1], ac)[0]; c[-1] += .01*ac[0]; k = ker@c
    t = np.arange(-N, 0); h = np.arange(H); G = k[h[:, None]-t]; X = np.linalg.solve(k[np.abs(t[:, None]-t)], G.T)
    mu = X.T@(r/S)[-N:]; v = np.maximum(k[0]-(X.T*G).sum(1), .02*k[0]); i = h % m
    return med[i]+s[i]*(mu+norm.ppf(Q)[:, None]*np.sqrt(v))


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if not np.isfinite(y[-KMAX*m:]).all() or len(y) < 5*m or np.mean(np.diff(y[-4*m:]) == 0) > .5: return b
        q = own(y, H, m, start.minute*6+start.second//10); w = np.interp(np.arange(H), LEAD, SHARE)
        q = np.sort(w*q+(1-w)*b, 0)
        if y.min() >= 0: q = np.maximum(q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
