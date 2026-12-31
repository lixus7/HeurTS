"""Bay Area hourly occupancy."""
import datetime as dt
from functools import lru_cache
import numpy as np
import base


def both(strength):
    return strength, strength


@lru_cache(None)
def holiday(day):
    # How much the morning and afternoon resemble Sunday.
    m, d, w = day.month, day.day, day.weekday()
    if (m,d) in ((1,1), (12,25), (7,4)):
        return both(1)
    if w == 0 and (m == 9 and d <= 7 or m == 5 and d >= 25
                   or (m,d) in ((12,26), (1,2))):
        return both(.9)
    if m == 11 and 19 <= d-w <= 25:  # week of fourth Thursday
        if w in (3,4):
            return both(1)
        if w == 5:
            return both(.5)
        if w < 3:
            return .2*(1+w), 0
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
    # The recorded commute moves one index earlier in summer.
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
    school = np.array([(8,22) <= (u.month,u.day) < (11,1) for u in dates])
    return days-days[0], h, w, off, school, dst


def shift(y):
    # Remove the typical daily level for each weekday before looking for a jump.
    z = y[-672:].reshape(4,7,24).mean(2)
    r = (z-np.median(z,0)).ravel()
    a = np.arange(4,26)
    gain = (r-r.mean()).cumsum()[a-1]**2*28/(a*(28-a))
    i = gain.argmax()
    return 28-a[i], gain[i]/(28*r.var()+y.var()+1e-10)


def profiles(x, a, weights, scale):
    # Pool Mon-Thu strongly. Give Friday, Saturday and Sunday more autonomy.
    b = np.arange(7)[:,None]
    pool = np.where((a<4)&(b<4), 1.5,
                    np.where((a<5)&(b<5), .15, .2*((a>=5)&(b>=5))))
    # Zeros include unobserved slots and stretches of sensor outage.
    W = ((pool+(a==b))*weights)[:,:,None]*(x>0)
    W /= np.maximum(W.sum(1,keepdims=True), 1e-12)
    ix = np.argsort(x,0)
    p = np.take_along_axis(W,ix[None],axis=1).cumsum(1)
    j = (p < .5).sum(1,keepdims=True).clip(max=len(x)-1)
    ordered = np.take_along_axis(x,ix,axis=0)
    mid = np.take_along_axis(ordered[None],j,axis=1)[:,0]
    # Smooth the weighted median, then move toward the mean in noisy slots.
    for _ in range(2):
        u = W/np.maximum(scale/12, abs(x-mid[:,None]))
        mid = (u*x).sum(1)/np.maximum(u.sum(1),1e-12)
    dev = x-mid[:,None]
    mad = (W*abs(dev)).sum(1)
    r = (.5*scale+2*mad)[:,None]
    f = mid+(W*np.clip(dev,-r,r)).sum(1)*mad/(mad+.5*scale)

    # Commute effects grow with the local variability and peak excess.
    excess = np.maximum(f-np.median(f[:,11:14]),0)
    v = mad[:4].mean(0)
    mild, strong = .1, .2
    f[0] -= 3*mild*v
    f[1:4] += mild*v
    f[3,5:10] -= mild*excess[3,5:10]
    f[4,5:10] -= strong*excess[4,5:10]
    f[:2,14:20] -= mild*excess[:2,14:20]
    f[3,13:20] += .15*mad[3,13:20]
    f[4,10:17] += strong*mad[4,10:17]
    f[4,17:20] -= mild*excess[4,17:20]
    f[3:5,20:] += .25*mad[3:5,20:]
    f[5:] -= strong*excess[5:]
    f[5,5:16] += .15*mad[5,5:16]
    f[6,5:11] -= .15*mad[6,5:11]
    cap = np.maximum(f[:4].max(0),np.median(f,1).max()+scale)
    f[5:] -= .5*np.maximum(f[5:]-cap,0)
    return np.maximum(f,0), mad


def model(y, start, H, q):
    n = len(y)
    d,h,w,off,school,dst = calendar(start,n,H)
    N = d[n-1]+1
    x = np.zeros((N,24))
    x[d[:n],h[:n]] = y
    age = N-1-np.arange(N)
    weights = np.exp(-age/24)*(1-off[:N,0])**2
    k,g = shift(y)
    if off[N-min(k,7):N,0].mean() > .15:
        g = 0
    weights[age>k] *= np.clip(1-(g-.15)*2.5,.2,1)
    scale = y.std()+1e-9
    curve,mad = profiles(x,w[:N],weights,scale)
    D,J = d[n:],h[n:]
    A = w[D]
    f = curve[A,J]
    e = off[D,(J>=11).astype(int)]
    e[(J>=10)&(J<=15)&(e<.8)] *= .5
    f += e*(curve[6,J]-f)
    gain = school[D]*(1-school[:N].mean())*(A<5)*(J>=6)*(J<=9)
    f += gain*(1-e)*(.3*mad[A,J]+.03*f)
    gap = np.maximum(f-np.maximum(curve[6,J],np.median(curve)+scale),0)
    f -= gap*e*(1-e)*2

    lags = np.arange(H)
    if g > .25:
        recent = np.median(y[-k*24:].reshape(-1,24),0)
        f += min((g-.25)*2,.65)*np.exp(-lags/336)*(recent[lags%24]-f)
    err = y[-24:]-curve[w[d[n-24:n]],h[n-24:n]]
    if off[d[n-24:n],0].mean() < .2:
        bias = np.median(err)
        f += bias*min(1,abs(bias)*2/scale)*np.exp(-lags/48)
    f += err[-1]*.5*np.exp(-lags/1.5)

    # Retain more of the baseline where the clocks agree.
    mix = np.where(dst[n:] == (dst[:n].mean()>.5), .3, .05)
    mix[e>.1] *= .5
    f += mix*(q.mean(0)-f)

    # Some instruments repeat an exact weekly profile, even on holidays.
    past = d[:n]*24+h[:n]
    z = x.ravel()
    match = z[past[-168:]] == z[past[-168:]-168]
    sim = match.mean()
    if sim > .3 and match[-12:].mean() < .25:  # repetition has just ended
        return .5*(q.mean(0)+f)
    if sim > .3:
        same = (D*24+J-past[-1]-1)%168+past[-1]+1-168
        f += min((sim-.3)*2,1)*(z[same]-f)
        if sim < .8:
            normal = np.median(z[same-168*np.arange(4)[:,None]],0)
            f += .5*np.minimum(lags/336,1)*(normal-f)
    return f


def predict(y, H, m, freq, start, name):
    q = base.base(y,H,m,freq,start,name)
    try:
        f = model(np.asarray(y,float),start,H,q)
        # Follow the same commute hour for the width of the interval.
        dst = calendar(start,len(y),H)[-1]
        offset = dst[len(y):].astype(int)-int(dst[:len(y)].mean()>.5)
        spread = (q-q.mean(0))[:,(np.arange(H)+offset).clip(0,H-1)]
        out = np.clip(f+spread,0,1)
        if out.shape == (9,H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
