import numpy as np, base
from datetime import datetime
from scipy.stats import norm
# 周表（past 里一周每 5 分钟的稳健平均）+ 最近偏离的小回归，跟底子混合；坏站的填补值认出来直接照抄。
HL, SHARE, KAP = 3., .15, 3.         # 越近的周越重（半衰期，周）；周一到周四互相借一成半；离群的日子降权
GAP, M = 2, 40                       # 伪起点两侧多空出几天不进周表；伪起点个数
KN = 720*((np.arange(12)+.5)/12)**2  # 步长分段的中心，每段各做一次小回归
SKIP = [datetime(2016, 7, 4)]        # 独立日，不当平日
RIDGE = 30.
CLEAN = .95                          # 如今在正常工作的站，从前的填补值不进周表
MIX = .2, .5, 40.                    # 自己占几成：起点处两成，几小时后升到七成，其余给底子
_S = {}


def smooth(v, k):
    p = np.pad(v, [(0, 0)]*(v.ndim-1)+[(k+1, k)], 'edge'); p[..., 0] = 0; c = np.cumsum(p, -1, dtype=float)
    return (c[..., 2*k+1:]-c[..., :-2*k-1])/(2*k+1)


def table(Z, R, tw):                 # Z：站×日×288，R：稳健权重，tw：目标星期×日 → 站×2016
    a = tw@(R*Z); b = tw@R; g = b.sum(1, keepdims=True)
    t = np.where(b > 1e-6, a/np.maximum(b, 1e-6), a.sum(1, keepdims=True)/np.maximum(g, 1e-6)).reshape(len(Z), -1)
    return smooth(np.concatenate([t[:, -9:], t, t[:, :9]], 1), 1)[:, 9:-9]


def dayw(D, l, r):                   # 每个目标星期用哪些日子；[l, r) 空出来
    d = np.arange(D); u = np.arange(7)[:, None]; w = np.where(d % 7 == u, 1., SHARE*((d % 7 < 4) & (u < 4)))
    return w*.5**(np.abs((D if r <= l else (l+r)/2)-d)/7/HL)*((d < l) | (d >= r))


def feats(y, p, F, h):               # 全部除过标准差。y、p：最近 720 步的真值和周表；F：后面 h 处的周表
    R = y-p; Q = smooth(R, 6); j = h % 288; a, b = Q[:, 432+j], Q[:, 144+j]; o = np.ones(F.shape)
    m = lambda v, n: v[:, -n:].mean(1)[:, None]
    lev = lambda n, c, lo, hi: np.clip((m(y, n)+c)/(m(p, n)+c), lo, hi)-1
    con = (np.abs(m(R, 720))/(m(np.abs(R), 720)+1e-9))**2                    # 一直偏同一边才算换了水平
    return np.stack([m(R, 6)*o, a, con*b, lev(72, .2, .3, 3)*F, lev(288, .2, .3, 3)*F,
                     lev(720, .2, .3, 3)*F], -1)


def fills(X):                        # 坏站的填补曲线：每周一字不差地重复的站，取最近一周（只有几种：车道数乘同一条曲线）
    n = X.shape[1]
    if n < 2304: return np.zeros((0, 2016))
    return np.unique(np.roll(X[(np.abs(X[:, 2016:]-X[:, :-2016]) < .5).mean(1) > .999, -2016:], n % 2016, 1), axis=0)     # 第 j 列对应第 j 步（模 2016）


def flags(X, P):                     # 哪些步是填补值；后面一周若还是填补，会是什么值（不知道就是 nan）
    n = X.shape[1]; t = np.arange(n); f = np.arange(n, n+720); ok = lambda d: smooth(d*1., 6) > .75
    E = np.zeros(X.shape, bool); g = E.copy(); v = np.full((len(X), 720), np.nan)
    if n > 2016: E[:, 2016:] = ok(np.abs(X[:, 2016:]-X[:, :-2016]) < .5)
    if len(P):
        J = np.argmax([(np.abs(X[:, -2016:]-p[t[-2016:] % 2016]) <= 1).mean(1) for p in P], 0); g = ok(np.abs(X-P[J][:, t % 2016]) <= 1)
    A = g | E
    if n > 2016: v = np.where(A[:, f-2016], X[:, f-2016], np.nan)           # 自己上周同一时刻是填补值，照抄
    if len(P): v = np.where((g[:, -288:].mean(1) > .5*A[:, -288:].mean(1))[:, None] | np.isnan(v) & (g[:, -2016:].mean(1) > .05)[:, None], P[J][:, f % 2016], v)
    return A*1., v


def ffeat(A, o, h):                  # 以后某一步还是填补值的几成把握：看最近占比和昨天、前天、上周同一时刻
    j = o+h-288*(h//288+1); m = lambda k: np.repeat(A[:, max(0, o-k):o].mean(1)[:, None], len(h), 1)
    return np.stack([m(72), m(288), m(720), m(2016), m(288) > .97, A[:, j], A[:, j-288], A[:, np.maximum(o+h-2016, 0)]], -1)


def ffit(A):
    h = np.arange(720)[::15]; W = []; B = [(ffeat(A, o, h), A[:, o+h]) for o in range(min(2736, A.shape[1]-1000), A.shape[1]-720, 96)]
    for d in range(3):
        F = np.concatenate([b[0][:, h//240 == d].reshape(-1, 8) for b in B]); y = np.concatenate([b[1][:, h//240 == d].ravel() for b in B])
        W.append(np.linalg.solve(F.T@F+5*np.eye(8), F.T@y))
    return np.array(W)


def fill(S, i, y, u):                # u：起点在 past 数组里的步数。返回填补值和该信它几成
    x = S['X'][i]; z = np.zeros(u); z[:len(x)] = x[:u]; z[u-len(y):] = y; h = np.arange(720)
    A, v = flags(z[None], S['P']); w = np.clip(1.5*(ffeat(A, u, h)[0]*S['B'][h//240]).sum(-1)-.25, 0, 1); w[np.isnan(v[0])] = 0
    return np.nan_to_num(v[0]), w


def build(past):
    N = list(past['series']); f0 = past['first']; f0 = f0[N[0]] if isinstance(f0, dict) else f0
    X = np.array([past['series'][k] for k in N], float); off = f0.weekday()*288+(f0.hour*60+f0.minute)//5
    n, L = X.shape; P = fills(X); A0 = flags(X, P)[0]; B = ffit(A0); E = off+L; D = -(-E//288); sd = np.maximum(X.std(1), 1e-3)[:, None]; X = X/sd      # 第 0 天是周一
    Z = np.zeros((n, D*288)); V = Z.copy(); Z[:, off:E] = smooth(X, 1); V[:, off:E] = 1-CLEAN*A0*(A0[:, -2016:].mean(1) < .5)[:, None]; Y = np.zeros((n, D*288)); Y[:, off:E] = X
    sk = [(s-f0).days+f0.weekday() for s in SKIP]
    for s in sk:
        if 0 <= s < D: V[:, s*288:s*288+288] = 0
    Z = Z.reshape(n, D, 288); V = V.reshape(n, D, 288); R = V.copy(); T = dayw(D, 0, 0); wd = np.arange(D) % 7
    for _ in range(4):
        d = np.abs(smooth(((Z-table(Z, R, T).reshape(n, 7, 288)[:, wd])*V).reshape(n, -1), 6)).reshape(Z.shape)
        R = V/(1+(d/(KAP*(d*V).sum((1, 2))/V.sum((1, 2)))[:, None, None])**2)
    full = table(Z, R, T); K = len(KN); ed = np.r_[0, (KN[1:]+KN[:-1]).astype(int)//2, 720]
    H = np.concatenate([np.linspace(ed[i], ed[i+1]-1, 8).astype(int) for i in range(K)]); G = [0]*K; C = [0]*K
    for o in np.linspace(off+720, E-720, M).astype(int):
        if any(o-720 < s*288+288 and o+720 > s*288 for s in sk): continue
        t = table(Z, R, dayw(D, (o-720)//288-GAP, (o+719)//288+1+GAP)); q = t[:, np.arange(o-720, o) % 2016]; F = t[:, (o+H) % 2016]
        A = feats(Y[:, o-720:o], q, F, H); e = np.clip(Y[:, o+H]-F, -3, 3)
        for i in range(K):
            a = A[:, 8*i:8*i+8].reshape(-1, A.shape[-1]); G[i] = G[i]+a.T@a; C[i] = C[i]+a.T@e[:, 8*i:8*i+8].ravel()
    W = np.array([np.linalg.solve(g+RIDGE*np.eye(len(g)), c) for g, c in zip(G, C)])
    return dict(N={k: i for i, k in enumerate(N)}, X=X*sd, P=P, B=B, f0=f0, off=off, sd=sd, T=full, W=W)


def state(past):
    k = past['key']
    if k not in _S:
        _S.clear(); _S[k] = None                     # 万一建不成，只试一次，以后直接退回 base
        _S[k] = build(past)
    return _S[k]


def point(S, i, y, o, h):            # o：起点在“周一为第 0 天”里的步数
    T = S["T"][i]; sd = S['sd'][i]; F = T[:, (o+h) % 2016]
    A = feats(y/sd, T[:, np.arange(o-720, o) % 2016], F, h); w = np.stack([np.interp(h, KN, v) for v in S['W'].T], 1)
    return np.maximum(F+(A*w).sum(-1), 0)*sd


def predict(y, H, m, freq, start, name, past):
    b = base.base(y, H, m, freq, start, name)
    try:
        S = state(past); i = S['N'][name]; y = np.asarray(y, float); u = int(round((start-S['f0']).total_seconds()/300))
        f = point(S, [i], y[None, -720:], S['off']+u, np.arange(H))[0]; g, w = [a[:H] for a in fill(S, i, y, u)]; c = b.mean(0)
        a = MIX[0]+MIX[1]*(1-np.exp(-np.arange(H)/MIX[2])); f = a*f+(1-a)*c; f = w*g+(1-w)*f
        s = np.minimum(.15*np.sqrt(np.maximum(f, 0)*S['sd'][i, 0]), f/1.3)*(1-.98*w)     # 对称散开，平均不变
        q = f+norm.ppf(np.arange(1, 10)/10)[:, None]*s
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return b
