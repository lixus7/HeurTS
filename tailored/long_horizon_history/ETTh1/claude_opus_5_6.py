"""ETTh1：调一次 base（底子自己会看 8192 步），再把点预测往“这条序列自己的常态”挪一点；常态都从 past 现算。分位数线整体平移，宽窄不动。
高压、中压有功：掺近 14 天日形状，光伏凹陷按太阳高低缩放；无功：往去年同期和全年中位数收；低压有功：反常时回常态；低压无功：两种状态；油温：去掉年周期后的近 30 天平均。"""
import numpy as np, datetime as dt
import base

ACTIVE = ('high useful load', 'middle useful load')
REACTIVE = ('high useless load', 'middle useless load')
_C = {}


def ramp(t, tau):
    return 1-np.exp(-t/tau)


def season(name, start, a, b):
    """base 年历里的年周期曲线（油温），第 a 到 b 步"""
    x = np.arange(a, b); doy = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+x/24
    return base._A._season(base.CARD[name]['months'], doy)


def rows(past, name):
    """past 按整天排成行，从 0 点起"""
    v = np.asarray(past['series'][name], float); v = v[(24-past['first'][name].hour) % 24:]
    D = v[:len(v)//24*24].reshape(-1, 24); return D[np.isfinite(D).all(1)]


def stats(past, name):
    """这条序列在 past 里的常态，每份历史只算一次；历史换了就扔掉旧的"""
    if _C.get('key') != past['key']: _C.clear(); _C['key'] = past['key']
    if name in _C: return _C[name]
    D = rows(past, name); d = np.median(D, 1); mu = np.median(d); o = dict(mu=mu, full=min(1, len(D)/365)**2, hi=np.quantile(D, .95), near=D[-14:].mean(0))
    o['sc'] = 1.4826*np.median(np.abs(d-mu))+1e-6
    o['day'] = np.median(D[np.abs(d-mu) < 3*o['sc']], 0)                 # 平常日子的日形状
    if name == 'low useless load':                                     # 两种状态：掉下去的日子占多少，来回跳有多快（几天就跳回的不算）
        thr = mu-.7*np.std(D)/.67; up = d > thr; nu, nd = up.sum(), (~up).sum(); j = np.diff((np.convolve(up, np.ones(7), 'same') > 3.5).astype(int)); a, b = (j < 0).sum(), (j > 0).sum()
        o.update(thr=thr, pd=nd/len(up), tau=float(np.clip(1/((a+.5)/(nu+30)+(b+.5)/(nd+7)), 8, 25)), up=np.median(D[up], 0))
    _C[name] = o; return o


def last_year(past, name, start, H):
    """去年同一段日子的平均水平；past 盖不住就返回 None"""
    v = past['series'][name]; i = round((start-past['first'][name]).total_seconds()/3600)-364*24
    return float(np.mean(v[i:i+H])) if i >= 0 and i+H <= len(v) else None


def solar(P, start, H):
    """光伏把白天压下去多少，会随太阳高低变：返回每一步要加的数。P 是近 14 天日形状（0 点起）。
    板子是斜的，季节差比水平面小，所以日照取平方根。纬度取东部省份的中间值，差几度不要紧。"""
    h0 = start.hour; night = P[[2, 3, 4, 5, 20, 21, 22]].mean(); dip = np.maximum(night-P, 0); dip[:7] = 0; dip[18:] = 0
    s = np.sqrt(base._A._sunlight(start-dt.timedelta(hours=8), 3600, np.arange(-14*24-h0, H), 32., 120.)); ref = s[:14*24].reshape(-1, 24).mean(0)
    h = (np.arange(H)+h0) % 24; return -dip[h]*(np.clip(s[14*24+h0:]/np.maximum(ref[h], .05), 0, 2)-1)


def point(p, y, H, start, name, past):
    y = y[-(len(y)//24*24):]; D = y.reshape(-1, 24); h = np.arange(H) % 24; t = (np.arange(H)+1)/24
    if name == 'oil temperature':                       # 去掉年周期后的近 30 天平均，再加回年周期
        s = (y-season(name, start, -len(y), 0)).reshape(-1, 24)[-30:].mean(0)
        return .7*p+.3*(s[h]+season(name, start, 0, H))
    o = stats(past, name); clock = lambda a: np.roll(a, -start.hour)
    if name in ACTIVE:                                  # 高压、中压有功
        return .8*p+.2*clock(o['near'])[h]+solar(o['near'], start, H)
    if name in REACTIVE:                                # 无功：水平漂，越远越往常态收；常态 = 去年同期占三分之二，全年中位数占三分之一（冬天本来就低，别拉向全年水平），历史不满一年就少收
        l = last_year(past, name, start, H); c = o['mu'] if l is None else (o['mu']+2*l)/3
        return p+ramp(t, 10)*.3*o['full']*(c-p.mean())
    if name == 'low useful load':                       # 近 21 天的日形状（削掉尖峰）和历史里平常日子的日形状各半，几天内回到常态水平
        R = D[-21:]; a = .5*np.median(R, 0)+.5*np.minimum(R, o['hi']).mean(0); n = clock(o['day'])
        s = .5*a+.5*(n-n.mean()+a.mean()); s = s[h]+.8*ramp(t, 5)*(n.mean()-s.mean())
        w = .2+.4*np.clip((abs(p.mean()-o['mu'])/o['sc']-1)/2, 0, 1)       # base 停在反常的水平上时，少信它；但尖峰哪天退说不准，最多六成
        return (1-w)*p+w*s
    if name != 'low useless load': return p
    up = np.median(D, 1) > o['thr']                     # 低压无功：两个状态分开算
    s = np.median(D[up], 0) if up.sum() > 4 else clock(o['up']); s = (s+.3*(o['up'].mean()-s.mean()))[h]
    if up[-1]: return .7*p+.15*s+.15*clock(o['up'])[h]     # 现在正常：掺正常日子的日形状，近期和全期各半
    g = ramp(t, o['tau'])*(1-.5*o['pd'])                # 现在掉着：先停在下面，按历史里的快慢回到常态
    return .5*p+.5*((1-g)*(.5*p+.5*np.median(D[~up], 0)[h])+g*s)   # 底子自己也会往回走，只补一半


def predict(y, H, m, freq, start, name, past):
    q = np.sort(base.base(y, H, m, freq, start, name), 0)
    try:
        y = np.asarray(y, float); p = q.mean(0); r = q+(point(p, y, H, start, name, past)-p)
        if r.shape == q.shape and np.isfinite(r).all(): return r
    except Exception:
        pass
    return q
