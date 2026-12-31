"""马德里街道车流（小时）。先调 base，再改它看不清的日子：节日、桥日、圣诞假、平安夜和除夕、长周末；平常日子掺一点“近几周同星期同钟点的中位数”。"""
import numpy as np, datetime as dt, base
O = dict(hol=.8, brk=.8, eve=.8, xmas=.8, lwe=1., pre=1., mix=(.3, .4), K=8, wid=.9)
NAT = {(1, 1), (1, 6), (5, 1), (5, 2), (5, 15), (8, 15), (10, 12), (11, 1), (11, 9), (12, 6), (12, 8), (12, 25)}   # 全国、马德里大区和马德里市的固定节日
MOVED = {dt.date(2018, 3, 29), dt.date(2018, 3, 30), dt.date(2019, 1, 7), dt.date(2019, 4, 18), dt.date(2019, 4, 19), dt.date(2019, 12, 9)}   # 复活节和挪到周一的
D1 = dt.timedelta(1)
def hol(d): return (d.month, d.day) in NAT or d in MOVED
def off(d): return hol(d) or d.weekday() > 4
def brk(d):
    """上班但学校放假或夹在节日中间的平日"""
    if off(d) or d.month == 12 and d.day in (24, 31): return False
    if (d.month, d.day) >= (12, 23) or (d.month, d.day) <= (1, 5): return True
    return d.weekday() == 4 and hol(d-D1) or d.weekday() == 0 and hol(d+D1)
def odd(d, name):
    c = base.CARD.get(name); return hol(d) or brk(d) or c is not None and d in c['days'] or (d.month, d.day) in ((12, 24), (12, 31)) or lw(d)
def lw(d):
    """长周末里的周六周日：周五或周一放假（周四放假、周五搭桥也算）"""
    k = d.weekday()
    if k < 5 or hol(d): return False
    f = d-(k-4)*D1; return hol(f) or hol(f-D1) or hol(f+3*D1)
def sm(d): return (7, 10) < (d.month, d.day) < (9, 6)
def table(y, start):
    """按当地日期排成一行一天；整段不动的读数（设备停报后补的）和不满一天的不要"""
    n = len(y); h0 = start.hour; pad = (24-(n-h0) % 24) % 24; z = np.r_[np.full(pad, np.nan), y, np.full((24-h0) % 24, np.nan)]
    same = np.r_[False, np.diff(z) == 0]; e = np.flatnonzero(np.diff(np.r_[0, same, 0].astype(int)))
    for a, b in zip(e[::2], e[1::2]):
        if b-a >= 12: z[max(a-1, 0):b] = np.nan
    T = z.reshape(-1, 24); last = start.date() if h0 else start.date()-D1
    return T, [last-(len(T)-1-i)*D1 for i in range(len(T))]
def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        r = fix(np.asarray(y, float), np.asarray(q, float), H, start, name)
        if r.shape == (9, H) and np.isfinite(r).all(): return r
    except Exception: pass
    return q
def fix(y, q, H, start, name):
    e = .02*np.nanmedian(np.abs(y))+1e-6; T, days = table(y, start); L = np.log(np.maximum(T, 0)+e); ok = np.isfinite(L).sum(1) > 15; P = {}
    good = [i for i in range(len(T)-1, -1, -1) if ok[i] and not odd(days[i], name)]
    def prof(k):
        if (k, sm(d)) not in P:
            a = [i for i in good if days[i].weekday() == k]; b = [i for i in a if sm(d) or not sm(days[i])]      # 暑假的水平不能拿来说秋天
            P[k, sm(d)] = np.nanmedian(L[(b if len(b) > 2 else a)[:O['K']]], 0)
        return P[k, sm(d)]
    lq = np.log(np.maximum(q[4], 0)+e); s = np.zeros(H); v = np.ones(H); h = np.arange(24)
    for i in range((H+start.hour+23)//24):
        d = start.date()+i*D1; k = d.weekday(); t = i*24-start.hour+h; g = (t >= 0) & (t < H); t = t[g]; p = None; add = 0.
        if (d.month, d.day) in ((12, 24), (12, 31)):
            p = prof(5).copy()-.12; p[:6] = prof(k)[:6]; p[22:] -= .7; w = O['eve']     # 早早收工回家吃饭
        elif (d.month, d.day) == (12, 25):
            p = prof(6).copy(); w = O['xmas']
            for a, b, x in ((1, 4, .5), (5, 9, -.25), (9, 13, -.7), (13, 15, -.2), (15, 18, -.45)): p[a:b] += x      # 后半夜聚会散场，上午空城，中午赴宴
        elif hol(d):
            p = prof(6)+.2*((h > 6) & (h < 10))-.1*(h > 11); w = O['hol']
            if k < 6: p[:6] = prof(k)[:6]                                                                      # 后半夜跟头一天走，不像周日
        elif brk(d): a = prof(k); p = a+.4*np.minimum(prof(5)-a, 0); w = O['brk']                                # 少的是早高峰，中午不少
        elif lw(d): add = -.08*O['lwe']
        elif not off(d) and hol(d+D1): add = .06*O['pre']*(h >= 10)
        if p is None: p = prof(k); w = 0. if sm(d) else O['mix'][0]+(O['mix'][1]-O['mix'][0])*min(i/10, 1); v[t] = O['wid'] if w and H > 100 and np.all(add == 0) else 1.
        s[t] = w*(p[g]-lq[t])+(add*np.ones(24))[g]
    f = np.exp(np.clip(s, -1.5, 1.5)); q = q[4]+(q-q[4])*v; return np.sort(np.maximum((np.maximum(q, 0)+e)*f-e, 0), 0)
