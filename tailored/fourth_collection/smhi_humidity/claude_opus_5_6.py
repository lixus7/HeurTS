"""smhi_humidity：base 与"离饱和还差多少"的站点模型混合。水平、上限、日变化都从当时的历史里现算。"""
import math, datetime as dt, numpy as np
from scipy.special import ndtr, ndtri
import base

QS = np.arange(1, 10)/10
# 站点：纬度、经度、十一月与十二月相对湿度中位数的常识值（%）
ST = {'9013': (57.4, 18.6, 92, 92), '25080': (67.8, 20.3, 90, 87), '62040': (56.0, 12.8, 91, 91), '66110': (56.2, 16.4, 89, 90),
      '83420': (58.9, 13.0, 91, 91), '96560': (59.9, 16.7, 95, 94), '99450': (59.8, 19.4, 86, 87), '106570': (61.0, 16.4, 94, 93),
      '114140': (61.3, 14.0, 95, 93), '123060': (62.1, 13.4, 87, 86), '139260': (63.4, 19.7, 88, 88), '147090': (64.2, 17.3, 94, 91),
      '161710': (65.0, 21.6, 87, 87), '167710': (66.1, 17.9, 92, 89), '173900': (67.0, 23.4, 92, 88), '182810': (67.4, 22.0, 91, 88), '192840': (68.4, 22.5, 91, 87)}
PAR = dict(dl=2., half=20., prior=8., w1=.55, tau=30., k0=2.5, sig=1., lag=1.5)   # 天、小时；w1 是本模型的份量


def sun(start, i, lat, lon):
    """太阳高度的正弦（夜里为零），时间为 UTC"""
    h = start.hour+start.minute/60+np.asarray(i, float); doy = start.timetuple().tm_yday+h/24
    dec = np.deg2rad(-23.44)*np.cos(2*np.pi*(doy+9)/365.25); la = math.radians(lat)
    return np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(np.deg2rad(15*(h+lon/15-12))), 0)


def rho(h, P):
    """湿度偏离正常的状态能留多久：天气过程两三天"""
    return .97*(.35*np.exp(-h/5.)+.65*np.exp(-h/P['tau']))


def wq(v, w, p):
    o = np.argsort(v); v = v[o]; c = np.cumsum(w[o]); c = (c-.5*w[o])/c[-1]; return np.interp(p, c, v)


def own(y, H, start, name, P=PAR):
    lat, lon, m11, m12 = ST[name]; n = len(y); g = np.isfinite(y); t = np.arange(-n, 0); a = -t/24.
    r = y[-21*24:]; cap = float(np.nanquantile(r, .99)); D = cap+P['dl']
    l = np.log(np.maximum(D-np.minimum(y, cap), P['dl']))
    s = sun(start, np.arange(-n, H)-P['lag']+.5, lat, lon); s0, s1 = s[:n], s[n:]
    # 日变化：同一天之内，太阳每升高一点，离饱和的差距扩大多少；向常识值收缩
    nd = n//24; L = l[n-nd*24:].reshape(nd, 24); X = s0[n-nd*24:].reshape(nd, 24); L = L-(np.nansum(L, 1)/np.maximum(np.isfinite(L).sum(1), 1))[:, None]; X = X-X.mean(1, keepdims=True)
    ok = np.isfinite(L); k = float(np.clip(((L*X)[ok].sum()+P['k0']*.02*24*5)/((X*X)[ok].sum()+.02*24*5), 0, 4))
    z = l-k*s0; w = .5**(a/P['half']); zg, w_ = z[g], w[g]
    # 水平：历史中位数与常识值按有效天数加权
    x = np.clip((start+dt.timedelta(hours=H/2)-dt.datetime(start.year, 11, 15)).total_seconds()/86400/30, -.5, 1); pm = m11+(m12-m11)*x
    ne = w_.sum()**2/(w_**2).sum()/24; med = wq(zg, w_, .5)
    pz = math.log(max(D-min(pm, cap-.5), P['dl'])); zz = zg+P['prior']/(P['prior']+ne)*(pz-med)
    # 现在的状态 -> 正态分数，按 rho 衰减
    j = np.flatnonzero(g[-6:])+n-6
    if len(j): c = np.exp((j-n+1)/2.); cur = float((z[j]*c).sum()/c.sum()); hh = np.arange(1, H+1)+n-1-j[-1]
    else: cur = float(np.median(zz)); hh = np.full(H, 999.)
    sd = .15; u = float(np.clip((w_*ndtr((cur-zz)/sd)).sum()/w_.sum(), .02, .98)); R = rho(hh, P)
    p = ndtr(R*ndtri(u)+P['sig']*np.sqrt(1-R*R)*ndtri(QS)[:, None])
    q = D-np.exp(wq(zz, w_, p)+k*s1)
    return np.clip(np.sort(q, 0), 5, 100)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); o = own(y, H, start, str(name)); h = np.arange(1, H+1)
        w = PAR['w1']*np.minimum(h/12., 1)
        q = np.clip(np.sort((1-w)*b+w*o, 0), 0, 100)   # 相对湿度不过百
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
