"""Hourly Portuguese loads, with customer-specific calendar and persistence."""
from datetime import timedelta
from functools import lru_cache

import numpy as np
from scipy.ndimage import correlate1d, uniform_filter1d as smooth
import base

D = 24
W = 7*D
M = 30*D
wt = np.exp(np.arange(-30, 0)/9)
eps = np.finfo(float).eps
cache = {}


@lru_cache(8)
def calendar(first, n):
    dates = [first+timedelta(days=i) for i in range(n)]
    d,w,m,j = np.array([(t.timetuple().tm_yday-1, t.weekday(), t.month, t.day)
                        for t in dates]).T
    last = (w==6) & (j>=25)
    dst = last*((m==10).astype(int)-(m==3))
    off = np.array([(t.month,t.day) in ((4,25),(5,1),(6,10),(8,15),(12,8))
                    for t in dates])
    closed = ((m==1)&(j==1)) | ((m==12)&(j==25))
    eve = (m==12) & ((j==31)|(j==24))
    return d,w,m,dst,off,closed,eve,j


def features(e, k):
    # Daily level and hour-specific deviations can persist at different rates.
    f = []
    s = np.exp(-k/(2*D))
    for n in (1,8,D,3*D):
        v = e[:,-n:].mean(1,keepdims=True)
        if n==1:
            f.append(v*np.exp(-k/3))
        else:
            f.extend([v*s,v+0*k])
    for n in (D,3*D):
        v = e[:,-n:].reshape(len(e),-1,D).mean(1)[:,k%D]
        f.extend([v*s,v])
    f.append(e[:,k%W-W])
    return np.stack(f,-1)


def memory(x):
    # Sample earlier origins at different hours, favoring shorter leads.
    k = np.r_[0:D:3,D:4*D:12,4*D:2*W:2*D,2*W:M:4*D]
    t = np.arange(M,len(x)-M,D+1)[:,None]
    avg = correlate1d(x.reshape(-1,D),wt/wt.sum(),axis=0,origin=len(wt)//2-1)
    p = avg.ravel()[t+np.arange(-D,0)]
    e = x[t+np.arange(-W,0)]-np.tile(p,(1,7))
    A = features(e,k).reshape(len(t)*len(k),-1)
    b = (x[t+k]-p[:,k%D]).ravel()
    C = A.T@A
    return np.linalg.solve(C+np.eye(len(C))*(.01*np.trace(C)+eps),A.T@b)


def learn(x, first):
    n = len(x)//D
    d,w,m,dst,off,closed,eve,_ = calendar(first,n)
    good = ~(off|closed|eve)
    a = x.reshape(n,D).astype(float)
    a[dst!=0,1] = (a[dst!=0,0]+a[dst!=0,2])/2
    avg = np.median(a.mean(1))
    if avg<=0:
        return None
    v = np.minimum(a/avg,np.median(a,0)*3/avg+1)

    def weekly(z):
        u = np.exp(np.arange(-n,0)/(6*30))*good
        mat = (np.arange(7)[:,None]==w)*u
        q = (mat@z)/mat.sum(1,keepdims=True)
        return q-q.mean(0)

    def annual(z):
        # Keep the latest fortnight for local calibration.
        keep = good.copy()
        if n>366:
            keep[-2*7:] = False
        b = np.zeros((366,D+1))
        np.add.at(b,d[keep],np.column_stack([z[keep],np.ones(keep.sum())]))
        for _ in range(2):
            b = smooth(b,5*7,axis=0,mode='wrap')
        r = b[:,:D]/np.maximum(eps,b[:,D:])
        r[b[:,D]<.2] = r[b[:,D]>=.2].mean(0)
        return r

    season = annual(v-weekly(v)[w])
    week = weekly(v-season[d])
    alt = week[6]-week[w[off]]
    err = (v-season[d]-week[w])[off]
    hol = np.clip(((alt*err).sum()+.5)/((alt**2).sum()+1),0,1)
    load = a.mean(1)
    rel = a/(smooth(load,5*7)[:,None]+eps)
    event = [rel[g].mean(0) if g.any() else v.mean(0) for g in (closed,eve)]
    c = min(.75,.5/(np.ptp(season.mean(1))+eps))
    season = c*season+(1-c)*season.mean(0)
    z = (v-season[d]-week[w])*good[:,None]
    coef = memory(z.clip(-3*z.std(),3*z.std()).ravel())
    low = np.median(load[(m==5)|(m==6)])
    amp = np.quantile(load[(m==7)|(m==8)],.75)/(low+eps)-1

    # Compare complete weeks on either side of past clock changes.
    jump = {}
    for sign in (-1,1):
        t = np.flatnonzero(dst==sign)
        t = t[(t>=7)&(t+7<n)]
        if t.size:
            def side(k):
                return v[t[:,None]+k+np.arange(7)].mean((0,1))
            diff = side(1)-side(-7)
            jump[sign] = (diff-np.median(diff)).clip(-.5,.5)
    return season,week,event,hol,coef,amp,jump


def adjust(y, H, start, name, past, b):
    key = past['key']
    if key not in cache:
        cache.clear()
    mem = cache.setdefault(key,{})
    if (y==0).mean()>.2 or (y[-5*D:]==0).all():
        return b
    if name not in mem:
        mem[name] = learn(past['series'][name],past['first'][name])
    if mem[name] is None:
        return b
    season,week,event,hol,coef,amp,jump = mem[name]
    j = np.arange(M+H)+start.hour
    day,h = j//D,j%D
    d,w,m,dst,off,closed,eve,dom = calendar(start-timedelta(days=30),int(day[-1])+1)
    special = (closed|eve)[day] | ((dst[day]!=0)&(h==1))
    delta = week[w]+off[:,None]*hol*(week[6]-week[w])
    a = season[d]
    if int(name[-3:])<=80 and amp>.5 and 5<=start.month<=9:
        jul = start.replace(month=7,day=1).timetuple().tm_yday
        sep = start.replace(month=9,day=1).timetuple().tm_yday
        ramp = np.clip(np.minimum((d-jul+7)/(3*7),(sep+3*7-d)/(5*7)),0,1)
        a = season.mean(0)+.75*amp*ramp[:,None]
    # Restore the evening step lost to calendar smoothing.
    for i in np.flatnonzero(dst):
        if dst[i] in jump:
            dist = np.arange(len(d))-i+.5
            step = np.sign(dist)*np.maximum(0,1-abs(dist)/(5*7))**2/2
            a[:,17:21] += .75*step[:,None]*jump[dst[i]][17:21]
    ref = (a+delta)[day,h]
    mu = y.mean()
    u = y/mu
    weight = (~special[:M]).reshape(-1,D)*wt[:,None]
    scale = (weight.ravel()@u)/(weight.ravel()@ref[:M]+eps)
    if not .2<scale<2:
        return b
    ref *= scale
    r = (u-ref[:M]).reshape(-1,D)
    med = np.median(r,0)
    cap = 3*np.median(abs(r-med),0)+.05
    bias = ((med+(r-med).clip(-cap,cap))*weight).sum(0)/weight.sum(0)
    e = ((r-bias).clip(-cap,cap)*(weight>0)).reshape(1,-1)
    k = np.arange(H)
    pred = ref[M:]+.9*bias[k%D]+features(e,k)[0]@coef

    # Limit extrapolation of very large two-day excursions.
    rate = r.mean(1)
    old,last = rate[:-2],rate[-2:]
    gap = abs(last.mean()-np.median(old))
    noise = np.median(abs(old-np.median(old)))+last.std()+.01
    change = np.clip(gap/noise-3,0,1)*min(1,gap*3,.25/(gap+eps))
    if change>0 and not special[M-2*D:M].any():
        pred += .75*change*(ref[M:]+r[-2:].mean(0)[k%D]-pred)
    for g,p in zip((closed,eve),event):
        ix = g[day[M:]]
        pred[ix] = p[h[M:][ix]]
    use = ((closed&(m==1))|(eve&(dom==31)))[day[M:]] & (k<W)
    pred[use] = .5*(pred[use]+u[k[use]-W])
    mix = np.where((closed|eve)[day[M:]],1,.9*(1-np.exp(-k/12)))
    # Once a week of peak season is observed, favor base within that season.
    peak = ((m==7)|(m==8))[day]
    mix *= 1-.75*peak[M-W:M].mean()*peak[M:]
    return (b+mix*(mu*pred-b))*(1+dst[day[M:]]*(h[M:]==1))


def predict(y,H,m,freq,start,name,past):
    q = base.base(y,H,m,freq,start,name)
    try:
        center = q.mean(0)
        pred = adjust(np.asarray(y,float),H,start,name,past,center)
        if pred is center:
            return q
        z = np.maximum(q+(pred-center),0)
        z *= np.maximum(0,pred)/np.maximum(z.mean(0),eps)
        if z.shape==(9,H) and np.isfinite(z).all():
            return z
    except Exception:
        pass
    return q
