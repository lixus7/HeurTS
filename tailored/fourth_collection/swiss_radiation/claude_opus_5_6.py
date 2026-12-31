"""瑞士地面太阳辐射：晴空曲线 × 晴朗指数（kt）的经验分布，水平向多年常识收缩，再和 base 混合。出错退回 base。"""
import datetime as dt, numpy as np, base
Q = np.arange(1, 10)/10
P = dict(tau=60., half=9, wb=.2, lam=.7, tilt=1., e=8.)
# 常识：各站十月、十一月、十二月总辐射多年平均的大致水平（W/m²），凭气候常识写的整数，不是从手上的数据算的
N = dict(ABO=(95, 57, 40), ARO=(112, 70, 53), BEZ=(76, 40, 28), BOL=(88, 50, 35), CGI=(89, 47, 33), CIM=(108, 70, 58), DEM=(80, 45, 32), EGO=(77, 40, 28), FAH=(82, 47, 34), GLA=(78, 41, 27), GRH=(100, 58, 40), HAI=(80, 43, 31),
         KLO=(76, 40, 28), LUG=(96, 56, 45), MOA=(77, 40, 28), MVE=(120, 78, 60), PAY=(84, 46, 32), PSI=(76, 40, 28), RUE=(82, 47, 35), SHA=(76, 40, 28), SPF=(84, 47, 33), TIT=(115, 76, 60), VIO=(80, 42, 26), ZER=(108, 62, 43))
MID = (288.5, 319., 349.5)


def clear(utc0, idx, lat, lon, s=600):
    """晴空总辐射（Haurwitz），十分钟平均；时间戳是这十分钟的末尾（"前十分钟"）。utc0 对应 idx = 0。返回 (辐射, 太阳高度正弦)"""
    g0 = h0 = 0.; d0 = (utc0-dt.datetime(utc0.year, 1, 1)).total_seconds()/86400; la = np.deg2rad(lat)
    for f in (-5/6, -.5, -1/6):
        t = d0+(np.asarray(idx, float)+f)*s/86400; g = 2*np.pi*(t-.5)/365.25; hr = (t % 1)*24
        dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
        eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
        sol = hr+lon/15+eq-12; x = np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(np.deg2rad(15*sol))
        z = np.maximum(x, 0); g0 = g0+1098*z*np.exp(-.057/np.maximum(z, 1e-3))/3; h0 = h0+x/3
    return g0, h0


def wq(v, w, q):
    """每列的加权分位数，v, w: (K, S)"""
    o = np.argsort(v, 0); v = np.take_along_axis(v, o, 0); w = np.take_along_axis(w, o, 0); c = np.cumsum(w, 0); c = (c-.5*w)/c[-1]; r = np.arange(v.shape[1]); out = []
    for x in q:
        i = np.clip((c < x).sum(0), 1, len(v)-1); a, b = c[i-1, r], c[i, r]; k = np.clip((x-a)/np.maximum(b-a, 1e-12), 0, 1); out.append(v[i-1, r]*(1-k)+v[i, r]*k)
    return np.array(out)


def tilt(w, x, target):
    """给日子重新加权，使加权平均的晴朗指数等于 target：晴天还是那样晴，只是多几天或少几天"""
    a, b = -15., 15.; x0 = x-x.mean()
    for _ in range(40):
        c = (a+b)/2; u = w*np.exp(c*x0); a, b = (c, b) if (u*x).sum()/u.sum() < target else (a, c)
    return w*np.exp(c*x0)


def clim(y, H, start, name, p=P):
    lat, lon = base.CARD[name]['sun']; D = min(len(y)//144, 80); F = H//144; y = y[-D*144:]
    C, S = clear(start, np.arange(-D*144, H), lat, lon); h = D*144
    off = np.nanmedian(np.where(S[:h] < -.12, y, np.nan)); off = off if np.isfinite(off) else 0.
    e = p['e']; kt = np.minimum(np.maximum(y-off, 0)/(C[:h]+e), 1.3).reshape(D, 144); Cd = C.reshape(-1, 144)
    act = Cd[:D]*np.isfinite(kt); sm = np.nansum(kt*act, 1)/np.maximum(act.sum(1), 1e-9); good = act.sum(1) > .7*Cd[:D].sum(1); sm = np.where(good, sm, np.mean(sm[good]))
    doy = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(-D, F)+.5
    nk = np.interp(doy, MID, np.array(N[name])/np.array([clear(dt.datetime(start.year, 1, 1)+dt.timedelta(days=int(t)), np.arange(144), lat, lon)[0].mean() for t in MID]))   # 这一天多年平均的晴朗指数
    sl = np.arange(-p['half'], p['half']+1); ws = np.exp(-.5*(sl/(p['half']/2+1e-9))**2); out = np.zeros((9, H)); age = np.arange(D, 0, -1.); w = np.exp(-age/p['tau'])*good+1e-9
    for f in range(F):
        now = (w*sm).sum()/w.sum(); usual = (w*nk[:D]).sum()/w.sum()                      # 近来的晴朗指数，和同一段日子多年平均的晴朗指数
        t = nk[D+f]*(now/usual)**(1-p['lam']); rat = np.clip(t/now, .6, 1.4)
        u = tilt(w, sm, now*rat**p['tilt']); X = np.minimum(kt*rat**(1-p['tilt']), 1.3)
        k = np.flatnonzero(S[h+f*144:h+f*144+144] > -.12); V = np.concatenate([X[:, (k+j) % 144] for j in sl]); W = np.concatenate([np.broadcast_to((u*b)[:, None], (D, len(k))) for b in ws])*np.isfinite(V)+1e-12
        out[:, f*144:f*144+144] = off; out[:, f*144+k] = wq(np.where(np.isfinite(V), V, 0), W, Q)*(Cd[D+f][k]+e)+off
    return out


def mix(b, y, H, start, name, p=P):
    q = clim(np.asarray(y, float), H, start, name, p); night = clear(start, np.arange(H), *base.CARD[name]['sun'])[1] < -.1
    return np.sort(np.maximum(np.where(night, b, p['wb']*b+(1-p['wb'])*q), 0), 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = mix(b, y, H, start, name)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
