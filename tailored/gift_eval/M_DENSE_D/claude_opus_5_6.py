"""马德里 30 个测点的日均车流。base.base 占两成；八成是自己把季节和假日洗掉、交给 base.refined 预测、再加回去的。"""
import datetime as dt, functools, numpy as np, base
DEBUG = False
FIX = {(1, 1), (1, 6), (5, 1), (5, 2), (5, 15), (8, 15), (10, 12), (11, 1), (11, 9), (12, 6), (12, 8), (12, 25)}   # 全国加马德里的假日
# 手写的先验（对数）：工作日放假比周日、周六放假比周日、长周末的周六、长周末的周日、夹在中间的工作日、假日前一天、圣诞假里的工作日、平安夜和除夕、圣诞假里的周末
PRI = {1: -.07, 2: -.04, 3: -.15, 4: -.08, 5: -.17, 8: .03, 6: -.15, 7: -.29, 9: -.1}
DIP = (182, 212, 226, 240, 251), (0, -.13, -.36, -.22, 0)          # 七八月马德里空城：一年里第几天，低多少（对数）；其余月份持平

@functools.lru_cache(None)
def easter(Y):
    a, b, c = Y % 19, Y//100, Y % 100; h = (19*a+b-b//4-(b-(b+8)//25+1)//3+15) % 30; l = (32+2*(b % 4)+2*(c//4)-h-c % 4) % 7; k = h+l-7*((a+11*h+22*l)//451)+114
    return dt.date(Y, k//31, k % 31+1)

@functools.lru_cache(None)
def hol(d):
    e = (d-easter(d.year)).days; p = d-dt.timedelta(1)
    return e in (-3, -2) or (d.month, d.day) in FIX or d.weekday() == 0 and (p.month, p.day) in FIX     # 假日碰上周日，挪到周一

@functools.lru_cache(None)
def kind(d):
    """0 平常；1 工作日放假；2 周六放假；3、4 长周末的周六、周日；5 夹在中间；6、7、9 圣诞假；8 假日前一天；-1 复活节那几天"""
    f = lambda k: d+dt.timedelta(k); w = d.weekday(); e = (d-easter(d.year)).days; md = d.month*100+d.day
    if -10 <= e <= 1: return -1
    if hol(d) and w < 5: return 1
    if md >= 1222 or md <= 105: return 9 if w > 4 else 7 if md in (1224, 1231) else 6
    if w == 5 and (hol(f(-1)) or hol(f(2))): return 3
    if hol(d) and w == 5: return 2
    if w == 6 and (hol(f(-2)) or hol(f(1))): return 4
    if w == 4 and hol(f(-1)) or w == 0 and hol(f(1)): return 5
    return 8 if w < 4 and hol(f(1)) else 0

def wash(y, H, start):
    """返回：洗平的历史（季节去掉，假日、停摆、坏点换成平常日子），要加回去的效应（对数），每天的类别。星期和节假日的大小都从手上的历史现算"""
    n = len(y); d0 = start.date(); D = [d0+dt.timedelta(i) for i in range(-n, H)]; K = np.array([kind(d) for d in D]); wd = np.array([d.weekday() for d in D])
    flat = np.r_[False, np.abs(np.diff(y)) < 1e-9]; ok = np.isfinite(y) & (y > .05*np.nanmedian(y)) & ~flat
    s = np.interp([d.timetuple().tm_yday for d in D], *DIP); L = np.log(np.where(ok, y, 1.))-s[:n]
    g = np.flatnonzero(ok & (K[:n] == 0)); r = g[g >= n-70]; r = r if len(r) >= 28 else g[-49:]                 # 平常的日子；最近十周
    c = np.array([np.median(L[r][np.abs(r-i) <= 7]) for i in r]); prof = np.array([np.median((L[r]-c)[wd[r] == w]) for w in range(7)])      # 每个星期几比半个月的水平高多少
    def near(i, w):                                          # 那一天前后最近四个平常的星期 w
        j = g[wd[g] == w]; return np.median(L[j[np.argsort(np.abs(j-i))[:4]]])
    E = {}; Z = L.copy()
    for i in np.flatnonzero(ok & (K[:n] > 0)): E.setdefault(int(K[i]), []).append((D[i], L[i]-near(i, 6 if K[i] in (1, 2) else wd[i])))   # 以往这类日子的高低
    for i in np.flatnonzero(~ok | (K[:n] != 0)): Z[i] = near(i, wd[i])
    ef = s[n:].copy()
    for h in range(H):
        k = int(K[n+h]); d = D[n+h]
        if k not in PRI: continue
        z = [e for _, e in E.get(k, [])]; xm = ((12, 25), (1, 1)); half = (d.month, d.day) in ((12, 22), (12, 23))    # 圣诞假头两天还有人上班、购物，只算一半
        if (d.month, d.day) in xm: z += 2*[e for q, e in E.get(1, []) if (q.month, q.day) in xm]                      # 圣诞、元旦多听往年的圣诞、元旦
        v = ((np.median(z)*len(z) if z else 0)+2*PRI[k])/(len(z)+2)*(.5 if half else 1)                                # 往例少时靠先验，先验顶两次往例
        if k in (1, 2): v += prof[6]-prof[wd[n+h]]                                                                      # 假日以周日为底
        if k in (3, 4) and hol(d+dt.timedelta(2-k)) and hol(d+dt.timedelta(5-k)): v -= .05                             # 前后都放假，四天连休
        ef[h] += v
    return np.exp(Z), ef, K[n:]

def predict(y, H, m, freq, start, name):
    q = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        z, ef, k = wash(np.asarray(y, float), H, start); lg = lambda x: np.log(np.maximum(x, 1e-3))
        c = lg(base.refined(z, H, 7, freq, name))+ef; w = np.where(k < 0, 0, .8); r = np.sort(np.exp((1-w)*lg(q)+w*c), 0)
        if r.shape == (9, H) and np.isfinite(r).all(): return r
    except Exception:
        if DEBUG: raise
    return q
