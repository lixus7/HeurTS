"""ETTm1：底子 + 五样东西：31 号冻结；起点前几天有冻结日时剪掉再问一次底子；高中压有功的水平往近一周靠一点；
无功的水平掺一点从 past 现算的小回归；停摆途中慢慢回到停摆前的样子；春节无功的下落。油温除了冻结直接交底子。"""
import datetime as dt
import numpy as np
import base

OIL = 'oil temperature'
PULL = {'high useful load': .3, 'middle useful load': .3}                            # 水平往近一周平均靠多少
REG = {'high useless load': .3, 'middle useless load': .3, 'low useless load': .2}   # 水平掺多少小回归
CUT = .5                              # 剪掉冻结日再算的那次底子占多少
NEAR = 288                            # 冻结日过去三天以内才剪
CNY = {2017: (1, 28), 2018: (2, 16)}  # 春节
WC = .5                               # 春节只见过一次，只信一半
MEM = {}


def on31(start, a, b):
    """第 a..b-1 步（0 是预测第一步）是不是在 31 号"""
    d = (np.arange(a, b)+start.hour*4+start.minute//15)//96
    day0 = dt.datetime(start.year, start.month, start.day)
    u = np.arange(d[0], d[-1]+1)
    return np.array([(day0+dt.timedelta(int(x))).day == 31 for x in u])[d-d[0]]


def stuck(y, k=48):
    """连续 k 步以上一动不动的地方（停摆、冻结）"""
    c = np.r_[0, np.flatnonzero(np.diff(y) != 0)+1, len(y)]
    n = np.diff(c)
    return np.repeat(n >= k, n)


def daymean(p):
    v = np.convolve(np.pad(p, (48, 47), 'edge'), np.ones(96)/96, 'valid')
    if len(p) >= 96: v[:48] = p[:96].mean(); v[-48:] = p[-96:].mean()
    return v


def smooth(a): return np.mean([np.roll(a, i, -1) for i in range(-2, 3)], 0)


def ramp(H): return 1-np.exp(-np.arange(H)/96)


# ---- 从 past 现算 ----
def week(w):
    """(N,672) 起点前一周 -> 日形、近一天的样子、水平、近三天、近一天、近三小时偏离"""
    x = w.reshape(len(w), 7, 96); pr = np.nanmean(x, 1); L = np.nanmean(pr, 1); d1 = x[:, -1]
    f = lambda a: np.where(np.isfinite(a), a-L, 0.)
    now = np.nanmean((w-np.tile(pr, (1, 7)))[:, -12:], 1)
    d = np.where(np.isfinite(d1), d1, pr)
    return smooth(pr)-L[:, None], smooth(d)-d.mean(1)[:, None], L, f(np.nanmean(x[:, -3:], (1, 2))), f(np.nanmean(d1, 1)), np.nan_to_num(now)


def rows(W, cl, h, k):
    """第 k 天第 h 格的 7 个特征，相对近一周水平"""
    a, b, L, l3, l1, now = W; o = np.ones(len(h))
    return L, np.stack([np.outer(l3, o), np.outer(l1, o), np.outer(now, o), np.outer(now, np.exp(-(h+k*96)/12)), a[:, h], b[:, h], cl[:, h]], -1)


def clean(past, name):
    """去掉停摆的历史、每天平均、第一天；换了新的历史就把旧的扔掉"""
    if MEM.get('key') != past['key']: MEM.clear(); MEM['key'] = past['key']
    if name not in MEM:
        v = np.asarray(past['series'][name], float).copy(); v[stuck(v)] = np.nan; f = past['first']
        MEM[name] = v, np.nanmean(v[:len(v)//96*96].reshape(-1, 96), 1), f[name] if isinstance(f, dict) else f
    return MEM[name]


def learn(past, name):
    """历史 -> 8 天各 7 个系数、平常日形"""
    v, dm, _ = clean(past, name); key = name+'|B'
    if key in MEM: return MEM[key]
    N = len(v); d = v[:N//96*96].reshape(-1, 96); co = smooth(np.nanmean((d-dm[:, None])[-120:], 0))
    o = np.arange(672, N-768, 31); w = v[o[:, None]+np.arange(-672, 0)]; g = np.isfinite(w).mean(1) > .7; o = o[g]; w = week(w[g])
    s = np.nanmedian([np.nanstd(v[i:i+1344]) for i in range(0, N-1344, 672)]); cl = co[(o[:, None]+np.arange(96)) % 96]; B = []
    for k in range(8):
        h = np.arange(1, 96 if k < 7 else 48, 4); L, X = rows(w, cl, h, k); X = X.reshape(-1, 7)/s
        r = ((v[o[:, None]+h+96*k]-L[:, None])/s).ravel(); g = np.isfinite(r) & np.isfinite(X).all(1); X = X[g]
        B.append(np.linalg.solve(X.T@X/len(X)+.01*np.eye(7), X.T@np.clip(r[g], -2.5, 2.5)/len(X)))
    MEM[key] = B, co
    return MEM[key]


def regress(x, H, t0, past, name):
    B, co = learn(past, name); cl = co[(t0+np.arange(96)) % 96][None]; p = []; w = week(x[None])
    for k in range(-(-H//96)):
        L, X = rows(w, cl, np.arange(96), k); p.append(L[0]+X[0]@B[min(k, 7)])
    return np.concatenate(p)[:H]


def spring(start, H, past, name):
    """春节前五天到后两周，工厂停工，无功掉下去：照上一个春节的样子挪"""
    c = CNY.get(start.year)
    if 'useless' not in name or c is None or start.year == 2017: return 0.
    _, dm, first = clean(past, name); i = (dt.datetime(2017, *CNY[2017])-first).days
    if i < 20 or i+15 > len(dm): return 0.
    w = dm[i-5:i+15]; w = np.where(np.isfinite(w), w, np.nanmean(w)); e = np.zeros(400); e[195:215] = w-np.nanmean(dm[i-20:i-6])
    r = (np.arange(-288, H)*900+(start-dt.datetime(start.year, *c)).total_seconds())//86400
    z = e[np.clip(r+200, 0, 399).astype(int)]
    return WC*(z[288:]-z[:288].mean())


def shift(p, y, H, start, name, past):
    """点预测 p 要挪多少"""
    if name == OIL: return 0.
    t0 = start.hour*4+start.minute//15; bad = stuck(y); x = np.where(bad, np.nan, y)[-672:]; ok = np.isfinite(x)
    if bad[-1] and start.day != 31 and not on31(start, -4, 0).any():                 # 正停摆着：慢慢回到停摆前一周的样子
        v = clean(past, name)[0]; v = v[:len(v)//96*96].reshape(-1, 96); v = v[np.isfinite(v).all(1)][-7:].mean(0)
        t = np.arange(1, H+1); w = t/(t+len(y)-1-np.flatnonzero(np.diff(y))[-1])      # 已经停了多久，大概还要停多久
        return w*(np.tile(smooth(v), H//96+2)[t0:t0+H]-p)
    if len(x) < 672 or ok.mean() < .6 or ok.reshape(7, 96).sum(0).min() < 2: return 0.
    d = 0.
    if name in PULL: d = d+PULL[name]*ramp(H)*(np.nanmean(x.reshape(7, 96), 0).mean()-daymean(p))
    if name in REG: d = d+REG[name]*ramp(H)*(daymean(regress(x, H, t0, past, name))-daymean(p))
    return d+spring(start, H, past, name)


def work(y, H, m, freq, start, name, past):
    y = np.asarray(y, float); n = len(y)
    q = base.base(y, H, m, freq, start, name)
    old = on31(start, -n, 0); fut = on31(start, 0, H); rule = True
    if old.any():
        i = np.flatnonzero(old)
        rule = bool(np.ptp(y[i]) == 0)                     # 历史里的 31 号真的冻着才信这条规律
        if rule and n-len(i) >= 480 and n-1-i[-1] < NEAR and name != OIL:
            if old[-1]: z = y.copy(); z[i] = y[i-96]       # 起点就在 31 号：用前一天顶上，时刻才对得齐
            else: z = y[~old]
            q = (1-CUT)*q+CUT*base.base(z, H, m, freq, start, name)
    try:
        d = shift(q.mean(0), y, H, start, name, past)
        if np.isfinite(d).all(): q = q+d
    except Exception:
        pass
    if rule and fut.any():
        i = np.flatnonzero(fut)
        if i[0] == 0: q[:, i[i < 96]] = y[-1]; i = i[i >= 96]
        if len(i): q[:, i] = q[:, max(i[0]-4, 0):i[0]].mean(1)[:, None]              # 冻在 30 号最后的数上
    return np.sort(q, 0)


def predict(y, H, m, freq, start, name, past):
    try:
        with np.errstate(all='ignore'): q = work(y, H, m, freq, start, name, past)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
