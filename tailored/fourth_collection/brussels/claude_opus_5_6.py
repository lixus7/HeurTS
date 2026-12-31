"""布鲁塞尔自行车计数器。底子照旧（年历 + 通用程序），再掺一份“按天看”的模型：
一天一个水平（天气决定，会回到平常），一条日内形状（平日、周六、周日各一条），停摆的日子先挖掉。"""
import datetime as dt, numpy as np, base
from scipy.stats import gamma

O = dict(w=.6, half=14., rho=.35, shape=21., c=3.)
FILL = dict(half=14., rho=.35, shape=21.)             # 填停摆用的那一份，参数固定
Q = np.arange(1, 10)/10
S = 96


def outages(y, need=40.):
    """计数器停摆：连着的零，照平常这段时间本该有 need 辆以上。返回停摆的格子，和眼下已经停了几格（0 是没停）"""
    n = len(y); z = np.where(np.isfinite(y), y, 0) == 0; bad = np.zeros(n, bool)
    e = np.flatnonzero(np.diff(np.r_[0, z.astype(int), 0])); runs = [(a, b) for a, b in zip(e[::2], e[1::2]) if b-a >= 8]
    long = np.zeros(n, bool)
    for a, b in runs:
        if b-a >= 60: long[a:b] = True
    x = np.where(long | ~np.isfinite(y), np.nan, y); k = np.arange(n) % S
    c = np.bincount(k[np.isfinite(x)], minlength=S); p = np.bincount(k[np.isfinite(x)], x[np.isfinite(x)], S)/np.maximum(c, 1)
    now = 0
    for a, b in runs:
        if p[k[a:b]].sum()*.6 >= need:
            bad[a:b] = True
            if b == n: now = b-a
    return bad, now


def smooth(p, w=1):
    x = np.r_[p[-w:], p, p[:w]]; k = np.r_[np.arange(1, w+2), np.arange(w, 0, -1)].astype(float); return np.convolve(x, k/k.sum(), 'valid')


def struct(z, H, a, wd0, O):
    """z 已去掉季节和节假日、按当地钟对齐；a 是起点在当地日子里的第几格，wd0 起点星期几。返回 (9,H) 和历史每格的期望"""
    n = len(z); N = (n-a+S-1)//S+1; i = np.arange(-n, H)+a; day = i//S; slot = i % S; D = np.arange(day[0], day[-1]+1); r = day-day[0]
    T = np.full((len(D), S), np.nan); T[r[:n], slot[:n]] = z; wd = (wd0+D) % 7; kind = np.where(wd < 5, 0, wd-4); g = np.isfinite(T)
    hist = D <= 0; age = -D.astype(float); ok = hist & (g.mean(1) > .5)
    if ok.sum() < 5: return None
    # 日内形状：每类日子一条，近的多算；周六周日样本少，往全体周末靠一点
    ws = np.where(ok, .5**(age/O['shape']), 0); P = np.zeros((3, S))
    def prof(w):
        A = np.nansum(np.where(g, T, 0)*w[:, None], 0); B = (g*w[:, None]).sum(0); return A, B
    for k in range(3):
        c = kind == k
        A, B = prof(ws*c)
        if (B > 0).all(): P[k] = A/B
        else: A, B = prof(ws*(kind > 0) if k and (ws*(kind > 0)).sum() > 0 else ws); P[k] = A/np.maximum(B, 1e-9)
    P = np.array([smooth(p) for p in P])+1e-3; P = P/P.sum(1, keepdims=True)
    # 每天的水平（对数），当天只看有数的格子
    t = np.full(len(D), np.nan)
    for d in np.flatnonzero(ok): t[d] = np.log((T[d, g[d]].sum()+3)/(P[kind[d], g[d]].sum()))
    w = np.where(np.isfinite(t), .5**(age/O['half']), 0.); t0 = np.where(np.isfinite(t), t, 0)
    # 星期几的差别和水平一起解，差别往“平日都一样、周末用均值”收
    X = np.zeros((len(D), 10)); X[:, 0] = 1; X[:, 1] = kind == 1; X[:, 2] = kind == 2; X[np.arange(len(D)), 3+wd] = 1
    R = np.diag([1e-9, .02, .02]+[2.]*5+[1e3]*2)
    v = np.ones(len(D))
    for _ in range(4):
        b = np.linalg.solve((X*(w*v)[:, None]).T@X+R, (X*(w*v)[:, None]).T@t0); e = np.where(np.isfinite(t), t-X@b, 0); s = np.sqrt((w*e*e*v).sum()/max(w.sum(), 1e-9))+.03; v = 1/np.maximum(1, np.abs(e)/(1.5*s))
    sd = np.sqrt((w*e*e).sum()/w.sum()+.02); sd = np.clip(sd, .15, .6)
    # 眼下的偏离按天衰减
    last = np.flatnonzero(np.isfinite(t))[-1]; fut = X@b; dev = e[last]*O['rho']**np.maximum(1, D-D[last])
    neff = w.sum()**2/(w**2).sum(); mu = np.exp(fut[r]+np.where(hist[r] & np.isfinite(t[r]), e[r], 0))*P[kind[r], slot]
    m = np.exp(fut[r[n:]]+dev[r[n:]])*P[kind[r[n:]], slot[n:]]; h = np.arange(H)/S
    # 每格的散布：天的水平 + 格内的多余波动 + 泊松
    f = np.isfinite(z) & (mu[:n] > 1); c2 = np.clip(np.sum((z[f]-mu[:n][f])**2-mu[:n][f])/max(np.sum(mu[:n][f]**2), 1e-9), .005, .5) if f.sum() > 50 else .05
    V = np.maximum(m, .02)*1.+m*m*(c2+sd**2*(1+1/neff)+.002*h); m = np.maximum(m, .02); q = gamma.ppf(Q[:, None], m*m/V, scale=V/m)
    return q, mu[:n]


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try: return _predict(y, H, m, freq, start, name)
    except Exception:
        return np.sort(np.nan_to_num(np.asarray(base.base(y, H, m, freq, start, name), float)), 0)


def mix(q, p):
    """以概率 p 已经恢复（分布是 q），否则是零"""
    H = q.shape[1]; o = np.zeros_like(q)
    for h in range(H):
        u = (Q-(1-p[h]))/max(p[h], 1e-9); o[:, h] = np.where(u <= 0, 0, np.interp(u, np.r_[0, Q, 1], np.r_[0, q[:, h], q[8, h]*1.3]))
    return o


def _predict(y, H, m, freq, start, name):
    bad, dead = outages(y); A = base._A; x = np.where(bad, np.nan, y)
    if np.isfinite(x).sum() < 5*S: return base.base(y, H, m, freq, start, name)
    z, H2, back = A.prepare(x, H, m, freq, start, base.INDEX_TZ, base.CARD.get(name))
    off = int(A._offsets(start, 900, 0, 1, base.INDEX_TZ, 'Europe/Brussels')[0]); loc = start+dt.timedelta(seconds=off)
    a = (loc.hour*60+loc.minute)//15; r = struct(z, H2, a, loc.weekday(), O); q2 = back(r[0])
    if bad.any():
        f = np.where(np.isfinite(z), z, struct(z, H2, a, loc.weekday(), FILL)[1]); q1 = np.sort(back(base.refined(f, H2, m, freq)), 0)
    else: q1 = base.base(y, H, m, freq, start, name)
    q = (1-O['w'])*q1+O['w']*q2
    if dead:
        D = dead/S; h = (np.arange(H)+1)/S; q = mix(q, h/(D+O['c']+h))
    q = np.maximum(np.sort(q, 0), 0)
    return q if np.isfinite(q).all() else base.base(y, H, m, freq, start, name)
