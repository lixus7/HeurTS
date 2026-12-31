"""Bay Area hourly occupancy."""
import datetime as dt
from functools import lru_cache
import numpy as np
import base


cache = {}
EPS = 1e-9


def both(x):
    return x, x


@lru_cache(1024)
def holiday(day):
    m, d, w = day.month, day.day, day.weekday()
    if (m,d) in ((1,1), (12,25), (7,4)):
        return both(1)
    if w >= 5 and (m,d) in ((12,26), (1,2)):
        return both(.8)
    if w == 0 and (m == 9 and d <= 7 or m == 5 and d >= 25
                   or (m,d) in ((12,26), (1,2))):
        return both(.9)
    if m == 11 and 19 <= d-w <= 25:  # week of fourth Thursday
        if w in (3,4):
            return both(1 if w==3 else .9)
        if w == 5:
            return both(.5)
        if w < 3:
            return .15*(1+w), 0
    if w < 5:
        if m == 12:
            if d in (24,31):
                return both(.8)
            if d > 25:
                return .65, .5
            if d >= 21:
                return .35, .15
        if m == 7 and d == 3:
            return both(.65)
        if w == 0 and m in (1,2) and 15 <= d <= 21:
            return .4, .25
        if m == 11 and d == 11 or m == 10 and w == 0 and 8 <= d <= 14:
            return .2, .15
    return both(0)


@lru_cache(128)
def calendar(start, n, H):
    # Commutes appear one hour earlier in summer.
    def sunday(y, m, day):
        a = dt.datetime(y, m, day, 2)
        a += dt.timedelta(days=6-a.weekday())
        return (a-start).total_seconds()//3600

    t = np.arange(-n, H)
    dst = np.zeros(t.size, bool)
    for yr in range(start.year-1, start.year+2):
        dst |= (t >= sunday(yr,3,8)) & (t < sunday(yr,11,1))
    days, h = divmod(t+start.hour+dst, 24)
    dates = [start.date()+dt.timedelta(days=i)
             for i in range(int(days[0]), int(days[-1])+1)]
    w = np.array([u.weekday() for u in dates])
    off = np.array([holiday(u) for u in dates],float)
    summer = np.array([(6,10) <= (u.month,u.day) < (8,22) for u in dates])
    winter = np.array([u.month >= 11 and u.day >= 19 for u in dates])
    return days-days[0], h, w, off, summer, winter, dst


def shift(y):
    # Remove weekly effects before testing a level break.
    z = y[-672:].reshape(4,7,24).mean(2)
    r = (z-np.median(z,0)).ravel()
    a = np.arange(4,26)
    gain = (r-r.mean()).cumsum()[a-1]**2*28/(a*(28-a))
    i = gain.argmax()
    return 28-a[i], gain[i]/(28*r.var()+y.var()+EPS)


def profiles(x, a, weights, s):
    b = np.arange(7)[:,None]
    pool = np.where((a<4)&(b<4), 1.5,
                    np.where((a<5)&(b<5), .15, .2*((a>=5)&(b>=5))))
    W = ((pool+(a==b))*weights)[:,:,None]*(x>0)
    W /= np.maximum(W.sum(1,keepdims=True), EPS)
    ix = np.argsort(x,0)
    p = np.take_along_axis(W,ix[None],axis=1).cumsum(1)
    j = (p < .5).sum(1,keepdims=True).clip(max=len(x)-1)
    ordered = np.take_along_axis(x,ix,axis=0)
    mid = np.take_along_axis(ordered[None],j,axis=1)[:,0]
    # Move noisy slots toward a winsorized mean.
    for _ in range(2):
        u = W/np.maximum(s/12, abs(x-mid[:,None]))
        mid = (u*x).sum(1)/np.maximum(u.sum(1),EPS)
    dev = x-mid[:,None]
    mad = (W*abs(dev)).sum(1)
    r = (.5*s+2*mad)[:,None]
    f = mid+(W*np.clip(dev,-r,r)).sum(1)*mad/(mad+.5*s)

    f[5:] -= .2*np.maximum(f[5:]-np.median(f[:,11:14]),0)
    return f, mad


def group(x):
    b = x.copy()
    b[:5] = x[:4].mean(0)
    b[5:] = x[5:].mean(0)
    return b


def common(past,start):
    # Typical day-of-week contrasts from the network.
    y = np.array([v[-24*7*12:] for v in list(past['series'].values())[::4]])
    d,h,w,off,*_ = calendar(start.replace(hour=0),y.shape[1],0)
    x = np.zeros((len(y),len(w),24))
    x[:,d,h] = y
    rows = [x[:,(w==i)&(off[:,0]<=.15)] for i in range(7)]
    m = np.stack([np.median(a,1) for a in rows])
    b = group(m)
    v = group(np.stack([np.median(abs(a-u[:,None]),1) for a,u in zip(rows,m)]))
    return np.mean(np.clip((m-b)/(v+.1*b+EPS),-2,2),1)


def adjust(f, mad, s, past, name, start):
    if past['key'] not in cache:
        cache.clear()
    C = cache.setdefault(past['key'],{})
    if None not in C:
        C[None] = common(past,start)
    r = C[None]*(mad+.1*f)
    f[:4] += .5*r[:4]
    f[4:] += .15*r[4:]
    if name not in C:
        y = past['series'][name][-52*168:]
        d,h,w,off,*_ = calendar(start.replace(hour=0),len(y),0)
        x = np.zeros((len(w),24))
        x[d,h] = y
        x[off[:,0]>.15] = 0
        n = len(y)//168*7
        a = np.stack([x[-n:][w[-n:]==i] for i in range(7)])
        m = np.ma.median(np.ma.masked_equal(a,0),1).filled(0)
        dev = np.where(a>0,a-m[:,None],0)
        count = (a>0).sum(1).clip(1)
        half = y.std()*.5
        v = abs(dev).sum(1)/count
        r = (half+2*v)[:,None]
        C[name] = m+np.clip(dev,-r,r).sum(1)/count*v/(half+v+EPS),v
    z,v = C[name]
    ratio = np.median((f+.1*s)/(z+.1*s))
    diff = np.where(z>0,z*ratio-f,0)
    avg = group(diff)
    # Lean on history for unusually noisy hours.
    fit = 1/(1+(abs(diff).mean()/(.15*s))**2)
    h = np.clip((mad+.2*s)/(v*ratio+.2*s),.5,1.5)
    f += .1*np.minimum(mad,v*ratio)
    return f+(.4*fit*diff*h+.2*(diff-avg))/(1+(avg/(.5*s+mad))**2)


def model(y, start, H, name, past, q):
    n = len(y)
    d,h,w,off,summer,winter,dst = calendar(start,n,H)
    N = d[n-1]+1
    x = np.zeros((N,24))
    x[d[:n],h[:n]] = y
    age = N-1-np.arange(N)
    weights = np.exp(-age/24)*(1-off[:N,0])**2
    k,g = shift(y)
    if off[N-min(k,7):N,0].mean() > .15:
        g = 0
    weights[age>k] *= np.clip(1-(g-.15)*2.5,.2,1)
    s = y.std()+EPS
    curve,mad = profiles(x,w[:N],weights,s)
    curve = adjust(curve,mad,s,past,name,start)
    D,J = d[n:],h[n:]
    A = w[D]
    f = curve[A,J]
    e = off[D,(J>=11).astype(int)]
    travel = winter[D] & (A<5) & (off[D,0]>.1) & (off[D,0]<.9)
    f += .3*travel*(J>=11)*(J<19)*(curve[A,(J+2)%24]-f)
    e[travel & (J<7)] *= .5
    e[(J>=10)&(J<=15)&(e<.8)] *= .5
    sun = curve[6,J]
    cap = np.maximum(sun,np.median(curve)+s)
    extra = (np.minimum(f,cap)-sun)*winter[D]*(A<5)*(J>=5)*(J<11)
    f += e*(sun-f)
    gain = (summer[:N].mean()-summer[D])*(A<5)*(J>=6)*(J<=9)
    f += gain*(1-e)*(.3*mad[A,J]+.03*f)
    f += (.5*extra-1.5*np.maximum(f-cap,0))*e*(1-e)
    quiet = (e==1)|((e>=.9)&(A==0))
    f *= 1-.15*(quiet&(J>=5)&(J<20))+.25*((e==1)&winter[D]&(J>=20))

    lags = np.arange(H)
    if g > .25:
        z = y[-k*24:].reshape(-1,24)
        jump = abs(z.mean()-y[:-k*24].mean())
        steady = jump/(z.mean(1).std()+EPS)
        gain = np.clip(steady/8,.25,1)*min(1,14/k)
        f += gain*min((g-.25)*2,.65)*np.exp(-lags/336)*(np.median(z,0)[lags%24]-f)
    err = y[-24:]-curve[w[d[n-24:n]],h[n-24:n]]
    if off[d[n-24:n],0].mean() < .2:
        bias = np.median(err)
        f += bias*min(1,abs(bias)*2/s)*np.exp(-lags/48)
    f += np.clip(err[-1],-s,s)*.4*np.exp(-lags)

    mix = .25 if g<.2 and dst.min()==dst.max() else .1
    f += (mix+.15*np.exp(-lags/24))*(q-f)

    # Check for imputed weeks.
    idx = d[:n]*24+h[:n]
    z = x.ravel()
    match = z[idx[-168:]] == z[idx[-168:]-168]
    sim = match.mean()
    if sim > .3 and match[-12:].mean() < .25:
        return .5*(q+f)
    if sim > .3:
        same = (D*24+J-idx[-1]-1)%168+idx[-1]+1-168
        f += min((sim-.3)*2,1)*(z[same]-f)
        if sim < .8:
            normal = np.median(z[same-168*np.arange(4)[:,None]],0)
            f += .5*np.minimum(lags/336,1)*(normal-f)
    return f


def predict(y, H, m, freq, start, name, past):
    q = base.base(y,H,m,freq,start,name)
    try:
        center = q.mean(0)
        dst = calendar(start,len(y),H)[-1]
        offset = dst[len(y):].astype(int)-int(dst[:len(y)].mean()>.5)
        i = (np.arange(H)+offset).clip(0,H-1)
        f = model(np.asarray(y,float),start,H,name,past,center[i])
        spread = (q-center)[:,i]
        out = np.clip(f+spread,0,1)
        if out.shape == (9,H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
