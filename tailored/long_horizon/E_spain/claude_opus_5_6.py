"""西班牙逐小时用电。源数据把每月 1-12 号的“日”和“月”读反了（按当地钟面）：标着 5 月 11 日的格子装的是 11 月 5 日。
先把每个格子还原到真实时刻，在真实时刻上做高斯过程（先验：年历、周末、节假日）；13 号以后再和 base（喂给它补干净的历史）平均。"""
import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import base

# 周日比平日低多少（对数，每 3 小时一个：1,4,...,22 点）；周六大约是周日的六成；周一凌晨低多少
SUN = np.array([-.07, -.11, -.26, -.33, -.25, -.23, -.23, -.10])
SAT = .6*SUN
MON = -.08
AUG = -.06                                   # 八月中旬放假
P = dict(lev=.05, ls=45., shp=.04, typ=.03, wea=.04, tau=5., wsh=.015, ar=.012, nug=.004, w=.8)
MAD, IDX, D0 = ZoneInfo('Europe/Madrid'), ZoneInfo('Etc/GMT-1'), dt.date(2015, 1, 1)


def swap(d): return dt.date(d.year, d.day, d.month) if d.day <= 12 else d


@lru_cache(2000)
def day(d):
    """真实日期 -> 类型(0 平日 1 周六 2 周日), 是否周一, 水平(对数), 年内第几天"""
    C = base.CARD['Spain']; p, l = C['days'].get(d, (None, 0.)); w = d.weekday(); k = max(w-4, 0)
    if p is not None and p.sum() > .5: k = max(k, 2 if p[6] >= p[5] else 1)
    n = d.timetuple().tm_yday; s = float(base._A._season(C['months'], np.array([n-.5]))[0])
    if d.month == 8: s += AUG*np.exp(-((d.day-14)/6)**4)
    return k, w == 0, s+l, n


def table(days):
    """每个真实日期的先验：24 小时"""
    h = np.arange(24); c = np.arange(1, 24, 3); O = {}
    for d in set(days):
        k, mon, s, n = day(d); f = np.full(24, s)
        if k: f = f+np.interp(h, c, SAT if k == 1 else SUN, period=24)
        elif mon: f = f+MON*np.clip((8-h)/3, 0, 1)
        O[d] = (f, k, n)
    return O


def tabs(p):
    """核只跟相差几小时有关的部分，先算成表"""
    t = np.arange(24*1100.); H1 = np.exp(-(np.sin(np.pi*t/24)/.55)**2)
    return .3**2*H1+np.exp(-t/(24*p['tau']))*(p['wea']**2+p['wsh']**2*H1)+p['ar']**2*np.exp(-t/6), H1


def kern(a, b, p, G):
    """a, b: (真实小时, 第几个日子, 每个日子的类型, 每个日子在年内第几天)"""
    s = np.abs(a[3][:, None]-b[3]); S = np.exp(-np.minimum(s, 365-s)/p['ls']); t = np.abs(a[0][:, None]-b[0])
    ex = lambda M: np.take(np.take(M, a[1], 0), b[1], 1)
    K = np.take(G[1], t); K *= ex(S*(p['shp']**2+p['typ']**2*(a[2][:, None] == b[2]))); K += np.take(G[0], t); K += p['lev']**2*ex(S)
    return K


def feat(days, hour, O):
    u = sorted(set(days)); ix = {d: i for i, d in enumerate(u)}; i = np.array([ix[d] for d in days])
    return (np.array([(d-D0).days for d in u])[i]*24+hour, i, np.array([O[d][1] for d in u]), np.array([O[d][2] for d in u], float)), np.array([O[d][0] for d in u])[i, hour]


def predict(y, H, m, freq, start, name, p=P, B=None):
    try: return work(np.asarray(y, float), H, m, freq, start, name, p, B or base.base)
    except Exception: return base.base(y, H, m, freq, start, name)


def gp(y, H, start, p):
    """真实时刻上的预测；horizon 里哪些格子日月对调；历史里对调的格子换成名义日期本来该有的样子"""
    n = len(y); T = [(start+dt.timedelta(hours=i)).replace(tzinfo=IDX).astimezone(MAD) for i in range(-n, H)]
    nom = [t.date() for t in T]; hr = np.array([t.hour for t in T]); tru = [swap(d) for d in nom]; bad = np.array([a != b for a, b in zip(nom, tru)])
    O = table(tru+nom); G = tabs(p); A, ma = feat(tru[:n], hr[:n], O); F, mf = feat(tru[n:], hr[n:], O)
    K = kern(A, A, p, G); K[np.diag_indices(n)] += p['nug']**2; r = np.log(np.maximum(y, 1.))-ma; c = r.mean()
    al = cho_solve(cho_factor(K, lower=True, overwrite_a=True, check_finite=False), r-c, check_finite=False)
    x = y.copy(); b = np.flatnonzero(bad[:n])
    if len(b): N, mn = feat([nom[i] for i in b], hr[b], O); x[b] = np.exp(kern(N, A, p, G)@al+c+mn)
    return np.exp(kern(F, A, p, G)@al+c+mf), bad[n:], x


def work(y, H, m, freq, start, name, p, B):
    g, f, x = gp(y, H, start, p); q = B(x, H, m, freq, start, name); o = q.mean(0)
    new = np.where(f, g, p['w']*g+(1-p['w'])*o); spread = q-o
    if f.any() and (~f).any(): spread[:, f] = spread[:, ~f].mean(1, keepdims=True)
    q = np.sort(new+spread-spread.mean(0), 0)
    if not np.isfinite(q).all() or q.max() > 2*y.max() or q.min() < .4*y.min(): raise ValueError
    return q
