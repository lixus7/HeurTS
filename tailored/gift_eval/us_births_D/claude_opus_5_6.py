"""美国每日出生数：每次调用现场拟合 log(出生数) = 平滑水平 + 星期(随年变) + 年内季节 + 节假日/特殊日子，
残差再做克里金外推。系数全部由当时拿到的历史现算；出错退回 base。"""
import numpy as np, datetime as dt
from functools import lru_cache
from scipy.special import stdtrit
import base
O = dict(hl=6., years=12, K=12, ridge=.2, knot=120., smooth=50., N=300, v1=3., t1=150., v2=.3, t2=4., v3=.2, t3=250., wide=1.4, special=1.25, grow=.15)
Z9 = stdtrit(5, np.arange(1, 10)/10)      # 自由度 5 的 t 分布分位数
D0 = dt.date(1969, 1, 1)
def nth(y, m, w, k):
    """某月第 k 个星期 w；k<0 为 31 天的月份里最后一个"""
    if k > 0: x = dt.date(y, m, 1); return x+dt.timedelta((w-x.weekday()) % 7+7*(k-1))
    x = dt.date(y, m, 31); return x-dt.timedelta((x.weekday()-w) % 7)
def easter(y):
    a = y % 19; b, c = divmod(y, 100); e = (19*a+b-b//4-(b-(b+8)//25+1)//3+15) % 30; q = (32+2*(b % 4)+2*(c//4)-e-c % 4) % 7
    m = (a+11*e+22*q)//451; z = e+q-7*m+114; return dt.date(y, z//31, z % 31+1)
def tags(d):
    y = d.year; w = d.weekday(); T = []; we = 'E' if w > 4 else 'W'; md = (d.month, d.day)
    for n, h, a, b in (('mem', nth(y, 5, 0, -1), -3, 3), ('lab', nth(y, 9, 0, 1), -3, 4), ('thx', nth(y, 11, 3, 4), -2, 4), ('pres', nth(y, 2, 0, 3), 0, 0), ('col', nth(y, 10, 0, 2), 0, 0), ('eas', easter(y), -2, 1)):
        k = (d-h).days
        if a <= k <= b: T.append(n+str(k))
    if md >= (12, 17) or md <= (1, 5): T.append('x%d_%d%s' % (*md, we))
    if md[0] == 7 and 3 <= md[1] <= 7: T.append('j%d%s' % (md[1], we))
    for n, f, m in (('jobs', (7, 3), (7, 5)), ('xobs', (12, 24), (12, 26)), ('nobs', (12, 31), (1, 2))):     # 节日落在周末，补在周五或周一
        if md == f and w == 4 or md == m and w == 0: T.append(n)
    if md == (2, 29): T.append('leap')
    if md in ((2, 14), (4, 1), (10, 30), (10, 31), (11, 1)): T.append('s%d_%d%s' % (*md, we))
    if d.day == 13: T += ['13'+we]+['13F']*(w == 4)
    return T
@lru_cache(None)
def design(N=9200):
    D = [D0+dt.timedelta(i) for i in range(N)]; wd = np.array([x.weekday() for x in D]); names = {}
    R = np.array([(i, names.setdefault(t, len(names))) for i, x in enumerate(D) for t in tags(x)]); Z = np.zeros((N, len(names))); Z[R[:, 0], R[:, 1]] = 1
    t = np.arange(N)/365.2425*2*np.pi; h = lambda k: [f(k*t) for f in (np.cos, np.sin)]; we = (wd > 4)*1.
    return Z, np.stack(sum([h(k) for k in range(1, O['K']+1)], []), 1), np.eye(7)[wd], np.stack([we*f for k in (1, 2) for f in h(k)], 1), wd
def own(y, H, start):
    o = O; y = np.asarray(y, float)[-int(365.25*o['years']):]; n = len(y); a = np.arange(n+H)-n
    g = np.isfinite(y) & (y > 0); l = np.interp(np.arange(n), np.flatnonzero(g), np.log(y[g]))
    i0 = (start.date()-D0).days-n; Z, F, W, I, wd = [x[i0:i0+n+H] for x in design()]
    if i0 < 0 or len(Z) < n+H or n < 1100: raise ValueError
    spec = Z.any(1); w = .5**(-a[:n]/(365.25*o['hl']))*g
    # 节假日的强度跟着“平日与周日的差”逐年变
    J = range(0, n-370, 182); G = [np.median(l[j:j+371][wd[j:j+371] < 5])-np.median(l[j:j+371][wd[j:j+371] == 6]) for j in J]
    s = np.polyval(np.polyfit(np.array(J)+185., G, 1), np.arange(n+H)); Z = Z*(s/s[n])[:, None]
    # 加权岭回归：水平是平滑折线
    kn = int((n+H)//o['knot'])+2; p = np.arange(n+H)/o['knot']; j = p.astype(int); B = np.zeros((n+H, kn)); r = np.arange(n+H); B[r, j] = 1-p+j; B[r, j+1] = p-j
    Wd = W[:, 1:]-W[:, :1]; X = np.hstack([B, Wd, Wd*(a/3652.)[:, None], I, F, Z]); u = X[:, kn:]
    A = (X[:n]*w[:, None]).T; M = A@X[:n]+np.diag(np.r_[np.full(kn, 1e-6), np.full(6, 1e-3), np.ones(10+F.shape[1]), np.full(Z.shape[1], o['ridge'])])
    D = np.diff(np.eye(kn), axis=0); M[:kn, :kn] += o['smooth']*D.T@D; b = np.linalg.solve(M, A@l)
    e = l-X[:n]@b; c = 4*np.median(abs(e[-2000:])); b = np.linalg.solve(M, A@(X[:n]@b+np.clip(e, -c, c))); e = l-X[:n]@b; u = u@b[kn:]
    # 残差克里金：慢水平 + 几天的短相关 + 各星期自己的慢偏差 + 噪声
    N = min(o['N'], n); r = (l-u[:n])[-N:]; med = np.median(r[-60:]); r = np.clip(r-med, -.15, .15); t = a[n-N:]; d = abs(t[:, None]-t[None, :N])
    C = o['v1']*np.exp(-d/o['t1'])+o['v2']*np.exp(-d/o['t2'])+o['v3']*(d % 7 == 0)*np.exp(-d/o['t3'])
    q = np.linalg.solve(C[:N]+np.diag(1.+spec[n-N:n]+99*~g[-N:]), np.c_[r, np.ones(N)]); mu = q[:, 0].sum()/q[:, 1].sum(); f = u[n:]+med+mu+C[N:]@(q[:, 0]-mu*q[:, 1])
    sd = o['wide']*np.median(abs(e[-1500:]))*(1+(o['special']-1)*spec[n:])*(1+o['grow']*(np.arange(H)/30-.5))
    return np.exp(f+sd*Z9[:, None])
def predict(y, H, m, freq, start, name):
    try:
        with np.errstate(all='ignore'): q = own(y, H, start)
        v = np.asarray(y, float)[-400:]
        if q.shape == (9, H) and np.isfinite(q).all() and q.max() < 2*np.nanmax(v) and q.min() > .4*np.nanmin(v): return np.sort(q, 0)
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
