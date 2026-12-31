import math, datetime as dt, numpy as np, base
from functools import lru_cache
# 新英格兰八个负荷区。base 的水平会停在最近的天气上，日内形状也停在上个月；这里算一条“常年天气”下的负荷，几天以后主要听它的。
# 盛夏比春秋高多少（对数，按 2016 年月均值取整，那年夏天偏热，已往下收一点）
COOL = {'Connecticut': .30, 'Maine': .11, 'New Hampshire': .22, 'Rhode Island': .33, 'Vermont': .12,
        'Northeast Massachusetts and Boston': .27, 'Southeast Massachusetts': .37, 'West and Central Massachusetts': .24}
# heat 隆冬比春秋高多少；bal 取暖的平衡点（华氏）；hot 2016 年夏天比常年多用的制冷；light 天黑后的照明；rho 最近一月的水平偏差留几成；
# keep、tau base 的权重从 1 降到 keep，约 tau 天；drift 全年均值换成无照明的水平，再加每年约 -1.5% 的节电和屋顶光伏；we 周六、周日
P = dict(heat=.17, bal=50., hot=1.25, light=.08, rho=.4, keep=.25, tau=3., drift=-.03, we=(-.09, -.12))


def _over(m, s):                                         # E max(T, 0)，T 是均值 m、标准差 s 的正态
    z = m/s; return s*math.exp(-z*z/2)/math.sqrt(2*math.pi)+m*(1+math.erf(z/math.sqrt(2)))/2


@lru_cache(8)
def _year(bal):                                          # 从常年日均气温推出一年里制冷、取暖的强弱，最高为 1
    t = 51+22*np.cos(2*np.pi*(np.arange(367)-205)/365.25)
    c = np.array([_over(x-63, 7.5) for x in t]); h = np.array([_over(bal-x, 7.5) for x in t]); return c/c.max(), h/h.max()


def _dst(x):
    a = dt.datetime(x.year, 3, 8, 2); a += dt.timedelta((6-a.weekday()) % 7); b = dt.datetime(x.year, 11, 1, 2); b += dt.timedelta((6-b.weekday()) % 7); return a <= x < b


@lru_cache(64)
def _clock(start, n, H):
    t = [start+dt.timedelta(hours=i) for i in range(-n, H)]
    hr = np.array([x.hour for x in t]); doy = np.array([x.timetuple().tm_yday for x in t]); wd = np.array([x.weekday() for x in t])
    sol = hr+.5+(75-71.5)/15-np.array([_dst(x) for x in t])                                   # 当地太阳时
    d = np.deg2rad(-23.44*np.cos(2*np.pi*(doy+10)/365.25)); la = math.radians(42.3)
    alt = np.sin(la)*np.sin(d)+np.cos(la)*np.cos(d)*np.cos(np.pi*(sol-12)/12)
    dark = np.clip(.5-alt/.3, 0, 1)*((hr >= 12) & (hr < 23))                                  # 傍晚天黑、人还醒着
    pc = 1+.4*np.cos(np.pi*(hr-16)/12)+.2*np.cos(np.pi*(hr-1.5)/6)                             # 制冷在一天里的样子：清早最弱，下午最强
    return hr, doy, wd, [x.date() for x in t], dark, pc


def climate(y, H, start, name, P=P):
    n = len(y); hr, doy, wd, day, dark, pc = _clock(start, n, H); c, h = _year(P['bal']); C = COOL[name]
    R = C*c[doy]*pc+P['heat']*h[doy]+P['light']*dark
    w7 = np.array([0.]*5+list(P['we'])); D = base.CARD[name]['days']; e = {}
    for d in set(day):                                                                        # 星期和节假日（年历上说像哪一天）
        k = d.weekday(); e[d] = w7[k]+(D[d][0]@(w7-w7[k])+D[d][1] if d in D else 0.)
    u = np.array([e[d] for d in day]); L = np.log(np.maximum(y, 1.))-R[:n]-u[:n]
    we = (wd >= 5)*1; k = we[:n]*24+hr[:n]; S = (np.bincount(k, L, 48)/np.bincount(k, minlength=48)).reshape(2, 24)       # 平日、周末各自的日内形状，从手上的历史现算
    now = (5*S[0].mean()+2*S[1].mean())/7
    norm = math.log(base.SCALE[name][0])-P['hot']*C*c[1:366].mean()-P['heat']*h[1:366].mean()-sum(P['we'])/7+P['drift']  # 常年水平
    return np.exp(S[we[n:], hr[n:]]+(1-P['rho'])*(norm-now)+R[n:]+u[n:])


def mix(q, y, H, start, name, P=P):
    f = climate(y, H, start, name, P); w = P['keep']+(1-P['keep'])*np.exp(-(np.arange(H)+.5)/24/P['tau'])
    return q+(1-w)*(f-q.mean(0))


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        r = np.sort(mix(q, np.asarray(y, float), H, start, name), 0)
        if r.shape == q.shape and np.isfinite(r).all() and r.min() > 0: return r
    except Exception: pass
    return q
