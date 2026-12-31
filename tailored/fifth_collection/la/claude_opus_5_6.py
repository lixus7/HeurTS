"""洛杉矶各市议会区每天的 311 请求。先把历史里的节假日和一次性尖峰换成平常日子，交给 base 的内核（保留年历的季节，关掉它的节日），再乘上自己的节日折扣。"""
import datetime as dt
import numpy as np
import base

MON, TUE, WED, THU, FRI, SAT, SUN = range(7)
CUT = 3.0        # 尖峰：对数残差超过几倍自己的稳健标准差
LEVEL = .985     # 秋冬请求缓慢回落，base 跟得慢半拍


def nth(y, mo, wd, k):
    d = dt.date(y, mo, 1); return d+dt.timedelta((wd-d.weekday()) % 7+7*(k-1))


def calendar(y):
    """日期 -> (种类, 数)。x：相对平常同一周几的倍数；w：相对周末水平的倍数；c：市府放假但照常收垃圾"""
    t = nth(y, 11, THU, 4); lab = nth(y, 9, MON, 1); D = dt.timedelta; C = {}
    C[dt.date(y, 7, 3)] = ('x', .70); C[dt.date(y, 7, 4)] = ('w', .70); C[dt.date(y, 7, 5)] = ('x', .80)
    C[lab-D(1)] = ('x', .75); C[lab] = ('x', .55); C[lab+D(1)] = ('x', 1.07)
    C[nth(y, 10, MON, 2)] = ('c', .80); C[dt.date(y, 11, 11)] = ('c', .80)
    C[t-D(1)] = ('x', .87); C[t] = ('w', .85); C[t+D(1)] = ('x', .68); C[t+D(2)] = ('x', .86); C[t+D(3)] = ('x', .90); C[t+D(4)] = ('x', 1.07)
    for d, f in ((21, .97), (22, .94), (23, .89), (24, .66), (26, .80)): C[dt.date(y, 12, d)] = ('x', f)
    C[dt.date(y, 12, 25)] = ('w', .72)
    return C


def normal(L, i, bad, k=6):
    j = [a for a in range(i % 7, len(L), 7) if a != i and not bad[a] and np.isfinite(L[a])]
    j = sorted(j, key=lambda a: abs(a-i))[:k]
    return float(np.median(L[j])) if len(j) >= 2 else np.nan


def clean(y, days, C, cut):
    """返回（洗过的历史，这条序列自己在“照常收垃圾的节日”上的对数折扣）"""
    n = len(y); L = np.log(np.maximum(y, 1.)); hol = np.array([d in C for d in days])
    N = np.array([normal(L, i, hol) for i in range(n)]); r = L-N; own = [r[i] for i in range(n) if hol[i] and C[days[i]][0] == 'c' and np.isfinite(r[i])]
    g = np.isfinite(r) & ~hol; s = 1.4826*np.median(np.abs(r[g]))
    bar = np.full(n, max(cut*s, .2)); bar[-7:] = np.maximum(bar[-7:], .5)           # 最近一周只有单侧邻居，分不清尖峰和新水平，偏得很远才洗
    out = g & (np.abs(r) > bar) if cut else np.zeros(n, bool)
    if out[-7:].sum() >= 4: out[-7:] = False                                    # 最近一周大半都偏：像是换了水平，不是尖峰
    N = np.array([normal(L, i, hol | out) if (hol | out)[i] else 0. for i in range(n)])
    z = y.copy(); k = (hol | out) & np.isfinite(N) & np.isfinite(y); z[k] = np.exp(N[k])
    return z, own


def factors(z, fut, C, own):
    f = np.ones(len(fut)); n = len(z); lev = lambda i: float(np.nanmedian(z[(n+i) % 7::7][-8:]))
    we = [i for i in range(7) if (fut[0]+dt.timedelta(i)).weekday() >= SAT]; W = np.exp(np.mean([np.log(max(lev(i), 1.)) for i in we]))
    for i, d in enumerate(fut):
        if d not in C: continue
        k, v = C[d]
        if k == 'x': f[i] = v
        elif k == 'w': f[i] = np.clip(v*W/max(lev(i), 1.), .15, 1.)
        else: f[i] = np.exp((np.log(v)*3+np.sum(own[-2:]))/(3+len(own[-2:])))
    return f


def core(y, H, m, freq, start, name, cut=CUT):
    y = np.asarray(y, float); n = len(y); d0 = start.date(); days = [d0+dt.timedelta(i-n) for i in range(n)]; fut = [d0+dt.timedelta(i) for i in range(H)]
    C = {}
    for a in {days[0].year, d0.year, fut[-1].year}: C.update(calendar(a))
    z, own = clean(y, days, C, cut)
    with np.errstate(all='ignore'):
        q = np.sort(np.asarray(base._A.forecast(base._R.predict, z.copy(), H, m, freq, start, base.INDEX_TZ, base.CARD.get(name), days=0), float), 0)
    return q, factors(z, fut, C, own), np.array([d in C for d in fut])


def predict(y, H, m, freq, start, name):
    try:
        q, f, h = core(y, H, m, freq, start, name)
        q = LEVEL*q*f; q = q[4]+(q-q[4])*np.where(h, 1.3, 1.)
        q = np.sort(np.maximum(q, 0), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
