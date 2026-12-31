"""PEMS04。①正被“按周模板”填数的站：照抄模板一周前的值。②其余的站：本站每个星期几的典型日曲线（历史先按全网系数对齐到最近），
加高斯过程从最近 720 步学到的偏离，占七成；底子占三成，分位数的宽度也借底子的。出错退回 base。"""
import datetime as dt, numpy as np, base
from scipy.ndimage import gaussian_filter1d as gf
HOL = {dt.date(2018, 1, 1): 2, dt.date(2018, 1, 15): 1, dt.date(2018, 2, 19): 1}   # 2：元旦，不用；1：上班较少的联邦假日
P = dict(a=.2, fri=.07, rec=20., rob=.2, shift=.2, jump=1.6, last=10, mix=.7, sm=4,      # 典型曲线：借别的工作日、周五的份量，半衰期（天），稳健门槛，水平跳变的范围，全网水平看几天，混合，平滑
         amp=.4, tm=24., ell=1.25, cross=.2, tau=2., tf=1., noise=.2, wn=.4, floor=.04)  # 高斯过程：幅度，三种时长和同钟点宽度（小时），平日周末之间的相关，噪声，残差下限
_C = {}
kind = lambda x: 7 if HOL.get(x) else x.weekday()


def store(past):
    """只留最新一份历史算出来的东西"""
    if past['key'] not in _C: _C.clear(); _C[past['key']] = {}
    return _C[past['key']]


def days(past, name):
    """整天的矩阵 (n,288)，每天是星期几、是不是假日"""
    f = past['first']; f = f[name] if isinstance(f, dict) else f; x = np.asarray(past['series'][name], float)
    o = -((f.hour*60+f.minute)//5) % 288; n = (len(x)-o)//288; D = [(f+dt.timedelta(minutes=5*o)).date()+dt.timedelta(i) for i in range(n)]
    return x[o:o+n*288].reshape(n, 288), np.array([d.weekday() for d in D]), np.array([HOL.get(d, 0) for d in D])


def network(past, p=P):
    """全网系数 (天,288)：把每一天乘到最近的水平（各站跟自己同星期几的中位数比，再取各站中位数）；以及假日像周日的份量（1 个系数的最小二乘）"""
    c = store(past)
    if 0 not in c:
        s = 0; R = []
        for q in past['series']:
            X, e, h = days(past, q); s = s+X/(X.std()+1e-6); B = X.reshape(-1, 24, 12).sum(2); M = np.zeros((7, 24))
            for j in set(e[h == 0]): M[j] = np.median(B[(e == j) & (h == 0)], 0)
            M = M[e]; R.append(np.where(M > 60, B/np.maximum(M, 1), np.nan))
        F = np.nanmedian(R, 0); F = np.where((F > 0) & (h == 0)[:, None], F, 1); F = gf(np.repeat(F, 12, 1), 2*p['sm'], axis=1, mode='nearest')
        a, b = np.median(s[(e == 0) & (h == 0)], 0), np.median(s[e == 6], 0)
        c[0] = np.median(F[h == 0][-p['last']:], 0)/F, float(np.clip((s[h == 1].mean(0)-a)@(b-a)/((b-a)@(b-a)), 0, 1)) if (h == 1).any() else 0.
    return c[0]


def wmean(A, w, rob):
    """加权的稳健平均（离群的天降权）"""
    m = (w*A).sum(0)/w.sum(0)
    for _ in range(4): u = w/np.maximum(np.abs(A-m), rob); m = (A*u).sum(0)/u.sum(0)
    return m


def table(past, name, p=P):
    """本站的典型曲线 (8,288)（周一..周日、假日）和残差的典型大小 (8,288)；同一份历史只算一次"""
    c = store(past)
    if name in c: return c[name]
    W, z = network(past, p); X, e, k = days(past, name); n = len(X); sd = X.std()+1e-6; X = X*W[-n:]; S = lambda v, **o: gf(v, p['sm'], axis=-1, **o)
    mid = lambda: np.array([np.median(X[(e > 4) == j], 0) for j in (0, 1)])[(e > 4)*1]                # 平日、周末各自的中位日
    l = X.sum(1)/np.maximum(mid().sum(1), 1); l = np.array([np.median(l[max(0, i-3):i+4]) for i in range(n)]); l = np.median(l[-5:])/np.maximum(l, 1e-3); g = np.abs(np.log(np.maximum(l, 1e-3)))
    X = X*np.where((g > p['shift']) & (g < p['jump']), l, 1.)[:, None]; Q = mid()                     # 水平跳变：对齐到最近的水平
    ok = 1-.99*((S(X) < .1*S(Q)) & (Q > .15*Q.max()))                                                 # 停摆的格子几乎不算
    A = gf(X, p['sm']/2, axis=1, mode='nearest'); r = .5**((n-np.arange(n))/p['rec'])*(k == 0); M = np.zeros((8, 288)); V = np.zeros((8, 288))
    for d in range(7):
        w = np.where(e == d, 1., np.where((d < 5) & (e < 5), np.where((d == 4) | (e == 4), p['fri'], p['a']), 0))*r; j = w > 0; M[d] = wmean(A[j], w[j, None]*ok[j], p['rob']*sd)
    B = ok*np.minimum((S(X, mode='nearest')-M[e])**2, sd*sd)
    for q in ([0, 1, 2, 3, 4], [5, 6]): j = np.isin(e, q) & (k == 0); V[q] = S(B[j].sum(0)/ok[j].sum(0), mode='wrap')
    M[7] = M[0]; V[7] = V[0]
    if (k == 1).any(): M[7] = (S(X[k == 1].mean(0), mode='nearest')+(1-z)*M[0]+z*M[6])/2              # 假日：本站上个假日、周一周日的混合，各一半
    c[name] = M, np.sqrt(V+p['floor']**2*(sd*sd+M*M))
    return c[name]


def cal(start, a, b):
    """第 a..b 步：离 start 当天零点的格数、日子类别"""
    t0 = dt.datetime(start.year, start.month, start.day); i = np.arange(a, b)+round((start-t0).total_seconds()/300); d = i//288
    return i, np.array([kind((t0+dt.timedelta(int(j))).date()) for j in range(d[0], d[-1]+1)])[d-d[0]]


def grid(start, a, b, k, T):
    """每 k 步一格：小时、典型值、残差大小、像周末的程度"""
    i, q = cal(start, a, b); g = lambda v: v.reshape(-1, k).mean(1); s = q[::k]
    return g(i/12.), g(T[0][q, i % 288]), g(T[1][q, i % 288]), np.where(s == 7, .5, s > 4)*1.


def kern(A, B, p):
    """偏差的相关：一天左右 + 同一钟点（同类日子更相关）+ 几小时 + 一小时"""
    z = np.abs(A[0][:, None]-B[0]); g = np.abs((z+12) % 24-12)
    return p['amp']**2*(np.exp(-z/p['tm'])+np.exp(-.5*(g/p['ell'])**2)*(1-(1-p['cross'])*np.abs(A[3][:, None]-B[3]))+np.exp(-z/p['tau'])+np.exp(-z/p['tf']))


def gp(y, H, start, T, p=P, k=6):
    n = len(y)//k*k; x = y[-n:].reshape(-1, k).mean(1); A = grid(start, -n, 0, k, T); B = grid(start, 0, -(-H//k)*k, k, T)
    z = (x < .1*A[1]) & (A[1] > .15*T[0].max())                                                       # 停摆的格子
    r = np.where(z, 0, np.clip((x-A[1])/A[2], -6, 6)); C = kern(A, A, p); v = p['noise']**2+p['wn']*np.maximum(A[1], 1)/k/A[2]**2+1e4*z; w = 1.
    for _ in range(3): a = np.linalg.solve(C+np.diag(v*w), r); w = w*np.maximum(1, np.sqrt(v)*w*np.abs(a)/2)**.5
    f = kern(B, A, p)@a*B[2]; j = np.arange(H); i, q = cal(start, 0, H)
    f = np.maximum(T[0][q, i % 288]+np.interp(j, np.arange(len(f))*k+(k-1)/2, f), 0)
    if z[-1]: e = np.argmin(z[::-1])*k/12; f = f*(1-np.exp(-(j+1)/12/min(2+2*e, 12)))                 # 起报时正停摆：停得越久，恢复得越慢（小时）
    return f


def copied(y, H, start, past, name, k=36):
    """最近 3 小时跟某个站一周前一模一样：是按周模板填的数，接着抄。有几个站都像时取最近一天最像的，一样像就取自己"""
    f = past['first']; o = []; L = min(len(y), 288)
    for q, s in past['series'].items():
        u = round((start-(f[q] if isinstance(f, dict) else f)).total_seconds()/300)-2016
        if u >= L and u+H <= len(s) and ((s[u-k:u] == y[-k:]) & (y[-k:] > 0)).mean() > .8: o.append(((s[u-L:u] == y[-L:]).mean(), q == name, q, u))
    if o: _, _, q, u = max(o); return np.asarray(past['series'][q][u:u+H], float)


def predict(y, H, m, freq, start, name, past):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); f = copied(y, H, start, past, name)
        if f is not None and np.isfinite(f).all(): return np.tile(f, (9, 1))
        c = b.mean(0); g = P['mix']*gp(y, H, start, table(past, name))+(1-P['mix'])*np.maximum(c, 0)
        q = np.sort(g+(b-c)*np.minimum(1, g/np.maximum(c-b.min(0), 1e-9)), 0)                         # 宽度收窄到不碰负数，均值不动
        return q if np.isfinite(q).all() and q.shape == (9, H) else b
    except Exception:
        return b
