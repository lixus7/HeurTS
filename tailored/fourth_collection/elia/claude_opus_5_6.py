"""比利时各省光伏：晴空模型 x 晴朗程度的分布（按常年阴晴重新加权），再跟 base 混合。出错退回 base。"""
import math, datetime as dt, numpy as np
import base
Q = np.arange(1, 10)/10
LOC = (50.8, 4.5)
O = dict(mix=.8, hl=30., rho=.25, slow=.15, kern=.1, prior=.9, dull=1.)
# 晴朗程度（发电 / 晴空发电）的常年月平均，一月到十二月：来自日照常识，不是来自这份数据
KM = np.array([.39, .44, .50, .55, .55, .55, .56, .56, .55, .50, .42, .37])
MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
EDGE = ([0, 1, 1.5, 2.5, 3.5, 5, 7, 9, 11.5, 14.5, 18, 90], [0, .02, .25, .52, .64, .72, .80, .85, .89, .94, 1, 1])


def kclim(doy):
    return np.interp(doy, np.r_[MID[-1]-365, MID, MID[0]+365], np.r_[KM[-1], KM, KM[0]])


def sky(doy, lat, lon):
    """doy：带小数的年内日（UTC，步子开头）。返回 晴空发电、水平面晴空辐照、时角 / 日落时角"""
    C = G = 0.
    for f in (1/6, .5, 5/6):
        t = doy+f/96; g = 2*np.pi*(t-1)/365.25; hr = (t % 1)*24
        dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
        eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
        a = np.deg2rad(15*(hr+lon/15+eq-12)); la = math.radians(lat)
        u = np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a); s = np.sin(la)*np.cos(dec)*np.cos(a)-np.cos(la)*np.sin(dec)
        p = np.maximum(u, 0); e = np.rad2deg(np.arcsin(np.clip(p, 0, 1))); am = 1/(p+.50572*(6.07995+e)**-1.6364)
        dni = 1.361*.7**(am**.678)*(u > 0); dif = .1307*p**.75; T = math.radians(35)
        h = dni*p+dif; t35 = dni*np.maximum(np.cos(T)*u+np.sin(T)*s, 0)+dif*(1+math.cos(T))/2          # 一半平铺，一半朝南斜 35 度
        w = np.interp(e, *EDGE); C = C+w*(h+t35)/6; G = G+w*h/3
        if f == .5: x = a/np.arccos(np.clip(-np.tan(la)*np.tan(dec), -1, 1))
    return C, G, x


def wq(v, w, tau):
    """每一列的加权分位数"""
    i = np.argsort(v, 0); v = np.take_along_axis(v, i, 0); w = np.take_along_axis(w, i, 0); c = (np.cumsum(w, 0)-.5*w)/w.sum(0)
    return np.stack([np.interp(tau, c[:, j], v[:, j]) for j in range(v.shape[1])], 1)


def solar(y, H, start, name, o=O):
    lat, lon = (base.CARD.get(name) or {}).get('sun') or LOC
    s = 96; n = len(y)//s*s; y = np.asarray(y, float)[-n:][-150*s:]; n = len(y); N = n//s
    d0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+1
    C, G, X = sky(d0+np.arange(-n, H)/s, lat, lon)
    c, g, x, Y = C[:n].reshape(N, s), G[:n].reshape(N, s), X[:n].reshape(N, s), y.reshape(N, s)
    top = c.max(); ok = np.isfinite(Y) & (c > .02*top); hi = np.isfinite(Y) & (c > .35*top)
    cap = np.quantile((Y[hi]/c[hi]), .93)                                                     # 晴天的上沿就是装机
    k = np.where(ok, Y/np.maximum(c, 1e-9)/cap, np.nan)
    W = np.where(ok, c, 0.); kd = np.nansum(np.where(ok, k, 0)*W, 1)/np.maximum(W.sum(1), 1e-9); good = W.sum(1) > .6*c.sum(1)
    kd = np.where(good, kd, np.nan); rr = (g.max(1)/c.max(1)); age = np.arange(N, 0, -1.)
    dd = d0+np.arange(-N, 0); an = kd-kclim((dd-1) % 365.25)                                  # 每天比常年晴多少
    j = np.isfinite(an); a7 = np.sum((an*np.exp(-age/10))[j])/(np.sum(np.exp(-age/10)[j])+5)
    last = an[-1] if j[-1] else 0.; q = np.zeros((9, H))
    for h in range(int(np.ceil(H/s))):
        sl = np.arange(h*s, min(H, (h+1)*s)); ct = C[n+sl]; day = ct > 1e-3*top
        if not day.any(): continue
        sl = sl[day]; ct = ct[day]; gt = G[n+h*s:n+(h+1)*s]; r1 = gt.max()/C[n+h*s:n+(h+1)*s].max()
        kk = k*((r1/rr)**o['dull'])[:, None]**(1-np.clip(np.nan_to_num(k), 0, 1))              # 阴天只剩散射光，跟水平面走，冬天比晴天缩得快
        kj = np.nansum(np.where(ok, kk, 0)*W, 1)/np.maximum(W.sum(1), 1e-9)
        target = kclim((d0-1+h) % 365.25)+o['slow']*5/3*a7+o['rho']**(h+1)*last*.8
        w0 = np.where(good, .5**(age/o['hl']), 0.); m0 = (w0*kj).sum()/w0.sum(); target = float(np.clip(m0+o['prior']*(target-m0), .2, .85))
        lo, hi_ = -12., 12.                                                                    # 指数倾斜：给阴天多些份量，直到平均晴朗程度等于目标
        for _ in range(40):
            l = (lo+hi_)/2; w = w0*np.exp(l*(kj-m0)); m = (w*kj).sum()/w.sum(); lo, hi_ = (l, hi_) if m < target else (lo, l)
        w = w0*np.exp(l*(kj-m0)); f = ok & good[:, None]
        v = kk[f]; wv = np.broadcast_to(w[:, None], f.shape)[f]; xv = x[f]
        ww = wv[:, None]*np.exp(-.5*((xv[:, None]-X[n+sl][None])/o['kern'])**2)+1e-15
        q[:, sl] = wq(np.repeat(v[:, None], len(sl), 1), ww, Q)*ct*cap
    return np.sort(np.maximum(q, 0), 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = solar(y, H, start, name)
        r = np.sort(O['mix']*q+(1-O['mix'])*b, 0)
        return r if r.shape == b.shape and np.isfinite(r).all() else b
    except Exception:
        return b
