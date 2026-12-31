"""立陶宛逐时气温：base 管头一天的细节，越往后越靠向“当地这个时节的常年气温 + 正在消退的偏差”；日夜起伏按时节缩小。"""
import numpy as np, datetime as dt, base

# 各站近年的年平均气温（常识估计，°C）：海边暖，东北冷
ANN = {'akmenes': 7.7, 'anyksciu': 7.7, 'birzu': 7.7, 'duksto': 7.3, 'jonavos': 8.0, 'jurbarko': 8.5, 'kalvarijos': 8.1, 'kelmes': 7.7,
       'kretingos': 8.7, 'kybartu': 8.6, 'lazdiju': 8.1, 'mazeikiu': 7.9, 'pagegiu': 8.7, 'panevezio': 7.9, 'prienu': 8.1, 'rietavo': 7.9,
       'sakiu': 8.3, 'siauliu': 7.9, 'skuodo': 8.1, 'taurages': 8.4, 'traku': 7.8, 'varenos': 7.5, 'vezaiciu': 8.2, 'zarasu': 7.4}
# 与年平均之差、日夜起伏（平均日曲线的最高减最低）、逐时偏差的标准差、中位数比平均数高多少：九月到一月的月中
MID = np.array([258, 288.5, 319, 349.5, 380.5])
DIF = np.array([4.6, -.2, -4.2, -7.2, -9.])
AMP = np.array([7.5, 4.8, 2.4, 1.5, 1.8])
SD = np.array([3.6, 3.9, 4.2, 4.6, 5.3])
SKEW = np.array([0., .05, .1, .25, .4])
WIN = np.array([-.38, -.40, -.42, -.44, -.46, -.47, -.45, -.36, -.08, .28, .60, .80, .88, .80, .55, .25, .05, -.06, -.13, -.18, -.23, -.28, -.32, -.35])
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])
P = dict(tau=85., slow=.25, w0=.75, w1=.25, cyc=1.)


def curve(v, d):
    return np.interp(d, MID, v)


def cycle(y, d, hr):
    """平均日曲线的形状：历史里减掉滑动日均，除以当时该有的幅度，再跟冬天常见的形状对半掺"""
    n = len(y); c = np.r_[0, np.cumsum(y)]; i = np.arange(12, n-12); r = (y[i]-(c[i+12]-c[i-12])/24)/curve(AMP, d[i])
    w = .5**((n-i)/(24*14)); g = np.array([np.sum(w*r*(hr[i] == k))/np.sum(w*(hr[i] == k)) for k in range(24)])
    g = (np.roll(g, 1)+2*g+np.roll(g, -1))/4; t = WIN/np.ptp(WIN); g = g-g.mean(); t = t-t.mean()
    k = np.clip(np.ptp(g), .6, 1.4)                                  # 这个站比一般的站起伏大还是小
    return .5*g*(k/max(np.ptp(g), 1e-6))+.5*t*k


def improve(q, y, H, start, name):
    n = len(y); g = np.isfinite(y)
    if g.sum() < 120 or not g[-24:].any(): return q
    y = np.interp(np.arange(n), np.flatnonzero(g), y[g])[-24*60:]; n = len(y)
    d0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400; idx = np.arange(-n, H); d = d0+idx/24
    if d0 < 200: d = d+365
    hr = (start.hour+idx) % 24; s = cycle(y, d[:n], hr[:n]); cyc = s[hr]*curve(AMP, d)
    cl = ANN[name.replace('-ams', '')]+curve(DIF, d)+curve(SKEW, d)
    a = y-cl[:n]-cyc[:n]; h = np.arange(1, H+1)
    now = np.sum(a[-12:]*.8**np.arange(12)[::-1])/np.sum(.8**np.arange(12)); w = .5**(np.arange(n)[::-1]/(24*15)); w = w*(np.arange(n)[::-1] >= 0)
    slow = P['slow']*np.sum(w*a)/np.sum(w); rho = np.exp(-h/P['tau'])
    med = cl[n:]+cyc[n:]+slow+rho*(now-slow); sd = curve(SD, d[n:])*np.sqrt(1-rho**2*.98)
    k = curve(SKEW, d[n:]); z = Z[:, None]*sd; z = np.where(z < 0, z*(1+.5*k), z*(1-.5*k)); own = med+z
    # base 自己的日曲线换成按时节缩放过的
    m = q[4]; days = H//24
    if days >= 3:
        x = m[:days*24].reshape(days, 24); b = (x-x.mean(1, keepdims=True))[1:].mean(0); t = np.arange(24)-11.5; b = b-t*(b@t)/(t@t)
        c = cyc[n:]; c0 = c[:24]-c[:24].mean(); ck = c0-t*(c0@t)/(t@t); B = np.tile(b, days+1)[:H]; C = np.tile(ck, days+1)[:H]*curve(AMP, d[n:])/curve(AMP, d[n])
        q = q+P['cyc']*(C-B)*np.minimum(h/6, 1)
    w = P['w1']+(P['w0']-P['w1'])*np.exp(-np.maximum(h-6, 0)/30)
    return w*q+(1-w)*own


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        r = np.sort(improve(q.copy(), np.asarray(y, float), H, start, name), 0)
        if r.shape == (9, H) and np.isfinite(r).all(): return r
    except Exception: pass
    return q
