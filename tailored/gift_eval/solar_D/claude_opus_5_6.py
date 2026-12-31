import numpy as np, base
Q = np.arange(1, 10)/10
WID, MIX, TILT = 40., .8, 25.          # 季节窗宽（天）、自己这份的权重、面板倾角

def clear(doy, tilt=TILT, lat=32.8):
    """晴天一天能收到的光（倾斜面板，相对值），按日序"""
    r = np.deg2rad; dec = r(23.45)*np.sin(2*np.pi*(284+doy)/365); L = r(lat); b = r(tilt)
    h = r(np.arange(-117.5, 120, 5))[:, None]
    sz = np.maximum(np.sin(L)*np.sin(dec)+np.cos(L)*np.cos(dec)*np.cos(h), 0)
    ci = np.maximum(np.sin(L-b)*np.sin(dec)+np.cos(L-b)*np.cos(dec)*np.cos(h), 0)
    beam = np.where(sz > .02, 1.2*.72**(1/np.maximum(sz, .03))**.678, 0)
    return ((beam*ci+.1*sz)*(1+.033*np.cos(2*np.pi*doy/365))).sum(0)

def season(y, H, start, wid=WID, tilt=TILT):
    n = len(y); d0 = start.timetuple().tm_yday; dh = d0+np.arange(-n, 0.); df = d0+np.arange(H)*1.
    g = np.isfinite(y); k = y[g]/clear(dh[g], tilt); o = np.argsort(k); k = k[o]; dd = dh[g][o]
    a = np.abs((df[:, None]-dd[None]+182.5) % 365-182.5)       # 一年里相隔几天
    w = np.exp(-.5*(a/wid)**2)+1e-9; c = (np.cumsum(w, 1)-.5*w)/w.sum(1)[:, None]
    return np.array([np.interp(Q, c[i], k) for i in range(H)]).T*clear(df, tilt)

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); s = season(y, H, start)
        q = np.sort((1-MIX)*b+MIX*s, 0)
        return np.maximum(q, 0) if np.isfinite(q).all() else b
    except Exception:
        return b
