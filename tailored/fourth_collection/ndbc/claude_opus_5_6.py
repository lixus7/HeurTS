"""NDBC 浮标有效波高：对数波高向"当月气候值 + 部分近期距平"回归，再与 base 按步数混合。
CL：各浮标 10、11、12、1 月的平均波高（米，凭多年气候常识，不是任何一年的实测），对数标准差，记忆时长（小时）。"""
import numpy as np, datetime as dt
import base
CL = {'46073': (3.2, 3.6, 3.7, 3.6, .42, 42), '46088': (.35, .45, .45, .45, .65, 18), '51101': (2.3, 2.7, 3.0, 3.1, .30, 48),
      '41004': (1.4, 1.4, 1.45, 1.5, .45, 36), '41010': (1.7, 1.75, 1.8, 1.85, .42, 42), '41041': (1.7, 1.95, 2.15, 2.25, .22, 60),
      '41047': (1.6, 1.8, 1.9, 2.0, .38, 48), '42001': (1.15, 1.35, 1.35, 1.45, .5, 32), '42035': (.9, 1.0, .95, 1.0, .42, 26),
      '42056': (1.1, 1.4, 1.45, 1.45, .38, 36), '44007': (.95, 1.1, 1.1, 1.1, .55, 26), '44011': (2.1, 2.5, 2.9, 3.0, .45, 34),
      '44020': (.6, .7, .75, .8, .55, 20), '46005': (2.8, 3.5, 3.7, 3.7, .38, 42), '46014': (2.3, 2.7, 3.0, 3.1, .35, 44),
      '46025': (1.0, 1.1, 1.2, 1.25, .30, 38), '46028': (2.2, 2.5, 2.7, 2.8, .35, 44), '46042': (2.1, 2.4, 2.7, 2.8, .36, 44),
      '46060': (.9, 1.0, 1.0, 1.0, .65, 22), '46069': (2.0, 2.2, 2.4, 2.5, .33, 42), '46077': (1.1, 1.3, 1.3, 1.3, .55, 24),
      '46083': (2.8, 3.1, 3.1, 3.0, .42, 36), '51002': (2.2, 2.4, 2.5, 2.5, .22, 60)}
Z = np.array([-1.2815516, -.8416212, -.5244005, -.2533471, 0, .2533471, .5244005, .8416212, 1.2815516])
MID = [dt.datetime(2026, 10, 16), dt.datetime(2026, 11, 15), dt.datetime(2026, 12, 16), dt.datetime(2027, 1, 16)]
P = dict(k=1400., g=.3, s0=.10, ss=1.05, a=.25, b=.9)


def model(y, H, start, name, p=P):
    c = CL[name]; l = np.log(np.maximum(np.asarray(y, float), .02)); n = len(l); s = c[4]*p['ss']; hr = np.arange(-n, H)/24
    x = [(d-start).total_seconds()/86400 for d in MID]; cm = np.interp(hr, x, np.log(c[:4]))-c[4]**2/2
    z = l-cm[:n]; ok = np.isfinite(z)
    if ok.sum() < 48: raise ValueError
    a = ok.sum()/(ok.sum()+p['k'])*z[ok].mean()                                   # 近期距平：历史越长越信
    age = np.arange(n-1, -1, -1.); w = np.exp(-age/3)*ok
    if w[age < 12].sum() == 0: now, old = z[ok][-1], np.exp(-age[ok][-1]/c[5])     # 浮标刚断过：当前值按断了多久打折
    else: now, old = (w*np.where(ok, z, 0)).sum()/w.sum(), 1.
    v = np.exp(-np.maximum(age-6, 0)/3)*(age >= 6)*ok; tr = np.clip(now-(v*np.where(ok, z, 0)).sum()/v.sum(), -.5, .5) if v[age < 18].sum() > 0 else 0.
    h = np.arange(1, H+1.); r = np.exp(-h/c[5])*old
    mu = cm[n:]+a+r*(now-a)+p['g']*tr*(1-np.exp(-h/4))*np.exp(-h/12)
    return np.exp(mu+np.sqrt(s*s*(1-r*r)+p['s0']**2)*Z[:, None])


def predict(y, H, m, freq, start, name, p=P):
    b = base.base(y, H, m, freq, start, name)
    try:
        w = p['a']+(p['b']-p['a'])*(1-np.exp(-np.arange(1, H+1)/24)); q = np.sort(w*model(y, H, start, name, p)+(1-w)*b, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
