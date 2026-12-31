"""医院月度计数：base 与“日历+收缩季节+年块水平”的小模型混合。"""
import numpy as np, datetime as dt, base
P = dict(w=.6, days=.5, wd=.5, half=5., ks=1., wide=1., l12=.5, pois=.5, dr=.25)
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])

def cal(start, i):
    """第 i 个月（相对起点）的日历暴露量（对数）：天数和周一到周五的天数。"""
    k = start.year*12+start.month-1+i
    a = dt.date(k//12, k % 12+1, 1); b = dt.date((k+1)//12, (k+1) % 12+1, 1); n = (b-a).days
    w = sum((a.weekday()+j) % 7 < 5 for j in range(n))
    return P['days']*np.log(n/30.44)+P['wd']*np.log(w/21.75)

def own(y, H, start):
    n = len(y); x = np.log(y+.5)
    c = np.array([cal(start, i) for i in range(-n, H)]); z = x-c[:n]
    # 以起点往回每 12 个月为一块，块内去均值：整块的跳档不会污染季节
    K = n//12; B = z[n-12*K:].reshape(K, 12); D = B-np.median(B, 1, keepdims=True); D = D-D.mean(1, keepdims=True)
    s = np.median(D, 0) if K > 2 else D.mean(0); s = s-s.mean()
    v = ((D-D.mean(0))**2).sum()/max(11*(K-1), 1)              # 块内噪声方差
    sig = max((D.mean(0)**2).sum()/11-v/K, 0.); sh = sig/(sig+P['ks']*v/K+1e-9)
    s = sh*D.mean(0)*.5+sh*s*.5; r = z[n-12*K:]-np.tile(s, K)
    u = .5**(np.arange(len(r))[::-1]/P['half']); u[:-24] = 0; lev = (1-P['l12'])*(u*r).sum()/u.sum()+P['l12']*r[-12:].mean()
    mid = lev+s[(np.arange(H)) % 12]+c[n:]; p0 = 1.2/np.mean(y[-12:]+.5)+.0016
    sd = np.sqrt((1-P['pois'])*np.median((D-s)**2)*2.2*(1+1/K)+P['pois']*p0)
    drift = np.abs(np.diff(B.mean(1))).mean() if K > 1 else 0.
    sd = P['wide']*np.sqrt(sd**2+(P['dr']*drift)**2*np.arange(1, H+1)/12)
    return np.exp(mid+Z[:, None]*sd)-.5

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        v = np.asarray(y, float)
        if len(v) < 24 or not np.isfinite(v).all() or v.min() < 0: return b
        q = P['w']*own(v, H, start)+(1-P['w'])*b
        return np.sort(np.maximum(q, 0), 0) if np.isfinite(q).all() else b
    except Exception: return b
