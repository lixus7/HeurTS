# 空气质量：一场污染或一阵北风只管三五天，base 却把起点当天的水平一直带下去。
# 所以一两天以后逐渐改成“最近一两个月里同一钟点的分位数”（常态），并按年内季节挪一挪。
import numpy as np, base
Q = np.arange(1, 10)/10
KIND = ('PM25', 'PM10', 'NO2', 'CO', 'O3', 'SO2')      # 北京 T1–T210：每站六种，依次排
AMP = dict(O3=.6, NO2=.2, CO=.2, SO2=.4, LON=.15)      # 年内起伏（对数幅度）；臭氧六月最高，燃烧排放的一月中最高
PEAK = dict(O3=160)                                    # 一年里第几天最高，没写的是第 15 天
DAYS = dict(PM25=60, PM10=60)                          # 常态看最近几天，没写的是 30
RAMP = (12, 72)                                        # 第几步开始掺常态，第几步掺满
FULL = .7                                              # 掺满时常态占几成
WEEK = 1.                                              # 伦敦的周末差别用几成（北京看不出周末）


def colq(X):                                           # 每列的九个分位数，跳过 nan
    X = np.sort(X, 0); c = np.isfinite(X).sum(0); t = np.maximum(c-1, 0); p = Q[:, None]*t
    a = p.astype(int); b = np.minimum(a+1, t); lo = np.take_along_axis(X, a, 0); hi = np.take_along_axis(X, b, 0)
    r = lo+(hi-lo)*(p-a); r[:, c < 6] = np.nan
    return r


def weekend(y, n, H, start):                           # 周末对平日的倍数，用最近 12 周现算，摊到整周平均为 1
    f = lambda i: (start.weekday()+(start.hour+i)//24) % 7 >= 5
    x = y[-2016:]; g = f(np.arange(-len(x), 0)); r = np.nanmean(x[g])/np.nanmean(x[~g])
    r = np.clip(r, .6, 1.2)**WEEK if np.isfinite(r) and len(x) == 2016 else 1.
    return np.where(f(np.arange(-n, H)), r, 1)/(1+2/7*(r-1))


def normal(y, H, start, kind):                         # 常态：同一钟点（前后各一小时）的分位数
    D = min(DAYS.get(kind, 30), len(y)//24); n = 24*D; day = np.arange(-n, H)/24+start.timetuple().tm_yday
    s = np.exp(AMP.get(kind, 0)*np.cos(2*np.pi*(day-PEAK.get(kind, 15))/365.25))
    if kind == 'LON': s = s*weekend(y, n, H, start)
    X = (y[-n:]/s[:n]).reshape(D, 24)
    q = colq(np.concatenate([np.roll(X, k, 1) for k in (-1, 0, 1)]))
    return np.tile(q, H//24+1)[:, :H]*s[n:]


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = base.base(y, H, m, freq, start, name)
    try:
        k = int(name[1:]); kind = KIND[(k-1) % 6] if k <= 210 else 'LON'
        if np.isfinite(y[-720:]).sum() < 240: return b # 最近一个月缺得太多：不动
        c = normal(y, H, start, kind)
        w = FULL*np.clip((np.arange(1, H+1)-RAMP[0])/(RAMP[1]-RAMP[0]), 0, 1)
        q = np.sort((1-w)*b+w*c, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
