"""西雅图环线车速（小时）。底子用 base，外面加三样：
1. 掺一点“同星期、同钟点”的加权历史分布（去掉假日），按步数定份额；
2. 真正放假的日子，直接用这条序列自己的周日（或周六）分布，base 只挪了一部分；
3. 刚过完假日时，先把历史里的假日换成平日再喂给底子，免得它以为路变空了。"""
import numpy as np, datetime as dt, base
Q9 = np.arange(1, 10)/10
MIX = (.2, .15, .15)     # 掺多少历史分布：两天的题；更长的题；最外两条分位数再多掺多少
WEEKS, HALF, NEAR = 36, 12., .3   # 看多少周、几周减半、相邻平日算几成
RECENT, EVE = 21, .2     # 几天内有过假日就先把历史补平；圣诞前几天向周六靠几成

def nth(y, mo, wd, k):   # 某月第 k 个星期几；k=-1 是最后一个
    if k > 0:
        d = dt.date(y, mo, 1); return d+dt.timedelta((wd-d.weekday()) % 7+7*(k-1))
    d = dt.date(y, mo, 31); return d-dt.timedelta((d.weekday()-wd) % 7)

def holiday(d):
    """(像哪一天, 几成)；None 是普通日子。"""
    y, k = d.year, (d.month, d.day); th = nth(y, 11, 3, 4)
    if k in ((1, 1), (7, 4), (12, 25)) or d in (th, nth(y, 5, 0, -1), nth(y, 9, 0, 1)): return 6, 1.
    if d.weekday() > 4: return None
    if d == th+dt.timedelta(1) or k in ((1, 2), (7, 3)): return 5, .85
    if k == (12, 24): return 5, .75
    if d.month == 12 and d.day > 25: return 5, .6
    return None

SOFT = lambda d: d in (nth(d.year, 1, 0, 3), nth(d.year, 2, 0, 3))    # 放半天假的：只从历史里剔除

def clim(y, start):
    """七天乘 24 点的分位数表 (9, 7, 24)，按星期一到星期日"""
    y = np.asarray(y, float); a = start.hour; y = np.r_[y, np.full((24-a) % 24, np.nan)]
    y = y[len(y) % 24:]; D = y.reshape(-1, 24)[-7*WEEKS:]; N = len(D); last = start.date() if a else start.date()-dt.timedelta(1)
    days = [last-dt.timedelta(N-1-i) for i in range(N)]; wd = np.array([d.weekday() for d in days])
    ok = np.array([holiday(d) is None and not SOFT(d) for d in days]); w0 = ok*.5**((N-1-np.arange(N))/7/HALF); out = np.zeros((9, 7, 24))
    for w in range(7):
        near = (np.abs(wd-w) == 1) & (wd < 4) & (w < 4); a_ = w0*((wd == w)+NEAR*near); s = a_ > 0; X = D[s]; A = a_[s]
        for h in range(24):
            g = np.isfinite(X[:, h]); x = X[g, h]; c = A[g]; o = np.argsort(x); x = x[o]; c = c[o]; C = np.cumsum(c)
            out[:, w, h] = np.interp(Q9, (C-.5*c)/C[-1], x)
    return out

def fill(y, start):
    """把历史里的假日换成最近三个同星期普通日子的中位数；最近 RECENT 天没有假日就返回 None"""
    y = np.asarray(y, float); n = len(y); a = start.hour; N = (n-a+23)//24; d0 = start.date()
    off = {k for k in range(-N, 1) if holiday(d0+dt.timedelta(k)) or SOFT(d0+dt.timedelta(k))}
    if not any(k >= -RECENT and holiday(d0+dt.timedelta(k)) and (k < 0 or a > 0) for k in off): return None
    z = y.copy(); at = lambda k: n-a+24*k+np.arange(24)      # 第 k 天各钟点在历史里的位置
    for k in off:
        r = sorted((abs(j), j) for j in range(-70, 71, 7) if j and k+j not in off and at(k+j)[0] >= 0 and at(k+j)[-1] < n)[:3]
        if not r: continue
        v = np.median([y[at(k+j)] for _, j in r], 0); i = at(k); g = (i >= 0) & (i < n); g &= np.isfinite(v); z[i[g]] = v[g]
    return z

def predict(y, H, m, freq, start, name):
    q0 = None; soft = False
    try:
        z = fill(y, start)
        if z is not None:
            q0 = np.asarray(base.refined(z, H, m, freq, name), float); soft = True
            if q0.shape != (9, H) or not np.isfinite(q0).all(): q0 = None
    except Exception: q0 = None
    if q0 is None: q0 = np.asarray(base.base(y, H, m, freq, start, name), float); soft = False
    try:
        C = clim(y, start); T = [start+dt.timedelta(hours=i) for i in range(H)]
        w = np.array([t.weekday() for t in T]); h = np.array([t.hour for t in T])
        a = ((MIX[0] if H <= 48 else MIX[1])+MIX[2]*np.abs(Q9-.5)/.4)[:, None]; q = (1-a)*q0+a*C[:, w, h]
        for i, t in enumerate(T):
            E = holiday(t.date())
            if E: k, p = E; q[:, i] = (1-p)*C[:, w[i], h[i]]+p*C[:, k, h[i]]
            elif soft and t.month == 12 and 20 < t.day < 24 and w[i] < 5: q[:, i] += EVE*(C[4, 5, h[i]]-C[4, w[i], h[i]])   # 圣诞前几天略空；base 的年历里已有
        q = np.sort(q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else q0
    except Exception: return q0
