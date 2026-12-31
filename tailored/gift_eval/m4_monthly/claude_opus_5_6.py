"""M4 月度：base 之上三处小改。历史短时 base 的成员少、没法自考，趋势和宽窄都容易过头。
① 历史长、全为正的，取对数再预测一遍，跟原来的平均（经济量按比例变）；
② 历史短，掺一份去季节的阻尼趋势指数平滑（M 竞赛里短月度序列的老实办法）；③ 历史短，分位数向中位数收一点。"""
import numpy as np, base

W0, N0, N1 = .3, 100., 200.     # 掺多少；N0 点以内掺满，N1 点以上不掺（正是 base 的自考成员从不听到听满的那一段）
S0 = .88                        # 宽窄：历史短时九条线收到这个倍数，历史长时不动
LOG = .5                        # 对数尺度上再预测一遍，占多少（历史长时）
PHI = .9                        # 每月趋势打的折

def deseason(y, H):             # 逐月偏差（去掉两头的平均），按它解释掉的方差打折
    n = len(y); x = y[-240:]; k = len(x); p = (np.arange(k)+n-k) % 12
    if n < 36: return x, np.zeros(H)
    l = np.convolve(np.pad(x, 6, 'edge'), np.r_[.5, np.ones(11), .5]/12, 'valid'); r = x-l
    s = np.array([np.mean(np.sort(r[p == j][-8:])[1:-1]) if (p == j).sum() > 3 else r[p == j].mean() for j in range(12)]); s -= s.mean()
    f = max(0., 1-np.var(r-s[p])/(np.var(r)+1e-12)); s = s*max(0., (f-.2)/.8)
    return x-s[p], s[(n+np.arange(H)) % 12]

def damped(y, H):               # 平滑系数在这条序列自己的历史上挑一步误差最小的
    y = y[-150:]; a = np.repeat([.2, .5, .8, 1.], 3); b = np.tile([.05, .2, .5], 4); l = np.full(12, y[0]); t = np.zeros(12); e = np.zeros(12)
    for v in y: g = l+PHI*t; d = v-g; e += abs(d); l = g+a*d; t = PHI*t+a*b*d
    i = int(np.argmin(e)); return l[i]+t[i]*np.cumsum(PHI**np.arange(1, H+1))

def predict(y, H, m, freq, start, name):
    q0 = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float); g = np.isfinite(x); n = int(g.sum())
        if n < 24 or m != 12: return q0
        x = np.interp(np.arange(len(x)), np.flatnonzero(g), x[g]); u = float(np.clip((N1-n)/(N1-N0), 0, 1)); q = q0.copy()
        if u < 1 and x.min() > 0:
            g2 = np.exp(base.refined(np.log(x), H, m, freq, 'log'))
            if np.isfinite(g2).all() and g2.max() < 3*max(x.max(), q0.max()): q += LOG*(1-u)*(g2-q0)
        if u > 0: z, s = deseason(x, H); q += W0*u*(damped(z, H)+s-q0[4])
        q = q[4]+(1+(S0-1)*u)*(q-q[4])
        if x.min() >= 0: q = np.maximum(q, 0)
        q = np.sort(q, 0); return q if q.shape == q0.shape and np.isfinite(q).all() else q0
    except Exception: return q0
