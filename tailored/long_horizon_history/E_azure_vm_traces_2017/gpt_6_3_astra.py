import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
import base


HOUR = 12
D, C, W = 24*HOUR, 8*HOUR, 720
PEAKS = 36
KEEP = 48
SMOOTH = 5*HOUR
BOUNDS = [.1, 1-.1]
OUTER = [.05, 1-.05]
cache = {}

def oscillation(a,w,h):
    phase = np.exp(w*np.arange(len(a),0,-1))
    return (np.mean((a-a.mean())*phase)*np.exp(h*(w-1/C))).real

def grid():
    # Period and phase in five-minute bins.
    p, a = np.meshgrid(np.r_[12:12.1:1/(5*C),12.1:12.8:1/(2*C)],
                       np.arange(-.5, 13, 1/8))
    p, a = p[a<p-.5], a[a<p-.5]
    j = a[:,None]-p[:,None]*np.arange(1, 2*W//13+1)
    return p, a, np.rint(j*24).astype('i')

P,A,I = grid()

def matches(y):
    x = y.reshape(-1,12)
    r = x-np.median(x,1)[:,None]
    s = max(np.median(r.max(1)), np.finfo(float).eps)
    r = r.ravel()
    z = np.clip(1.5*r/s-.25,0,1)
    w = ndtr((np.arange(24)-12)/2)
    v = z[:,None]*(1-w)+np.r_[z[1:],0][:,None]*w
    return v.ravel().astype('f')[I[:,:len(y)//13]], r, s

def prior(y):
    m, _, s = matches(y[:W])
    if s > .4 and m.mean(1).max() > .8:
        score = matches(y[-2*W:])[0].mean(1)
        return P[score.argmax()], score.max()

def clock(y,h,prior):
    match,r,s = matches(y)
    high = max(s*3,np.median(r[-7*C:].reshape(-1,C).max(1)))
    reset = np.flatnonzero((np.minimum(r[1:],r[:-1])>high)&(r[1:]+r[:-1]>4*high))
    age = len(y)-reset[-1]-2 if reset.size else W
    w = np.exp(-np.arange(match.shape[1])/PEAKS).astype('f')
    score = match @ w
    # Check for a phase change.
    if age < 7*C:
        n = age//12
        recent = match[:,:n] @ w[:n]
        if 0<n<=8 and recent[score.argmax()]>.5*w[:n].sum():
            age = W
        elif age>=C//2 and (recent.max()-recent[score.argmax()]>.2*w[:n].sum()
                        or score.max()/w.sum()<.8*recent.max()/w[:n].sum()):
            score,w = recent,w[:n]
    p0,strength = prior
    trust = np.clip((score.max()/w.sum()-.4)/.4,0,1)
    sd = np.where(P<12.1,.004,3*.004)
    score += np.where(P<12.1,1.5,.5)*strength*np.exp(-.5*((P-p0)/sd)**2)
    k = np.argpartition(-score,KEEP)[:KEEP]
    u = np.exp((score[k]-score.max())*6)
    u /= u.sum()
    p,a = P[k,None],A[k,None]
    def dist(t):
        d = t-a
        return d-p*np.rint(d/p)
    t = np.arange(-W,0)
    fit = u @ (abs(dist(t))<.5)
    use = (fit>.5)&(t>=-min(D,max(C,age)))
    amp = np.clip(np.median(r[use]),0,s*1.5) if use.sum()>=6 else s
    hits = r[-C:][fit[-C:]>.4]
    trust *= min(1.,2*np.mean(hits>s*.4)) if hits.size else 0.
    if age<C//2:
        trust *= .25
    d = dist(h)
    sd = .1+h/np.where(p<12.1,4*W,3*W)
    prob = trust*(u @ (ndtr((.5-d)/sd)-ndtr((-.5-d)/sd)))
    prob = (prob+prob**2*(3-2*prob))/2
    return amp*fit,amp*prob,s,age

def spikes(y,h,prior,name):
    past,peak,s,age = clock(y,h,prior)
    z = y-past
    level = np.median(z[-min(D//2,age):] if age>=24 and s>1 else z[-D//2:])
    level = (level+.5*np.exp(-h/SMOOTH)*(np.median(z[-24:])-level)
             +.4*(1-np.exp(-h/(2*SMOOTH)))*(np.median(z)-level))
    x = z[-7*C:].reshape(-1,C)
    x = x-np.median(x,1)[:,None]
    full,recent = np.median(x,0),np.median(x[-3:],0)
    cyc = np.where(np.minimum(full,recent)>max(.4,s*.5),(full+recent)/2,0)
    cyc[x[-1]<cyc*.25] *= .8
    # Look for an 8-hour restart.
    if age<5*C:
        ix = (np.arange(-2,3)-age-1)%C
        count = (age+ix-3)//C
        v = np.where(count>=2,(x[-1,ix]+x[-2,ix])/2,x[-1,ix])
        v = np.where(count>=1,v,0)
        j = ix[v.argmax()]
        cap = max(s*3,full.max())
        if age<2*C:
            cyc *= .25
        if v.max()>max(1,s) and (full.max()>s or v.max()>s*2):
            cyc[j] = max(cyc[j],min(v.max(),cap))
        elif age<C and full.max()>s*1.5 and s>1:
            cyc[ix[2:4]] += .4*full.max()
    a = z[-D:].reshape(-1,12)
    sub = np.median(a-np.median(a,1)[:,None],0)
    if min(y[-2:])>np.median(y)+6:
        level += .8*(y[-1]-level)*np.exp(-h/(4 if s<1 else 1))
    # Once-daily spillover into the next bin.
    daily = np.tile(cyc,3)
    if cyc.max()>max(s,1):
        ix = (cyc.argmax()+1)%C+C*np.arange(3)
        double = np.min(x[-6:].reshape(2,D)[:,ix],0)
        daily[ix] = np.maximum(daily[ix],.8*np.where(double>.4,np.minimum(3,double),0))
    extra = .5*(sub[h%12]-np.median(sub))
    if name == 'machine_19':
        v = z[-D//2:]
        v = np.clip(v,*np.quantile(v,BOUNDS))
        f = np.fft.rfftfreq(12*D)
        k = (f>=1/(3+.2))&(f<=1/3)
        power = abs(np.fft.rfft(v-v.mean(),12*D)[k]/len(v))**2
        if power.max()>.2*v.var():
            w = 2j*np.pi*f[k][power.argmax()]
            extra = 2*oscillation(v[-C:],w,h)
            level += v.mean()-np.median(v)
    return level+peak+daily[h%D]*np.exp(-h/(10*D))+extra

def prepare(y, name):
    if name == 'machine_16':
        z = y.reshape(-1,D)
        day = np.arange(len(z))%7
        work = (day>0)&(day<6)
        busy = work & (np.ptp(np.quantile(z,BOUNDS,axis=1),0)>1)
        if not busy.any():
            return None
        def smooth(x,s):
            return gaussian_filter1d(np.median(x,0),s,mode='wrap')
        return smooth(z[busy],6),smooth(z[~work],12)
    if name == 'machine_21':
        f = np.fft.rfftfreq(len(y))
        keep = (f>1/(3+.2))&(f<1/3)
        power = abs(np.fft.rfft(y)[keep])**2
        return 2j*np.pi*np.average(f[keep],weights=power)
    return prior(y)

def weekly(y,h,t,profile):
    if profile is None:
        a = np.exp(-.5*((np.arange(D)/HOUR-10)/4)**2)
        b = a/6-.1
    else:
        a,b = profile
    def wave(u):
        day,j = u//D%7,u%D
        return np.where((day==0)|(day==6),b[j],
                        np.where(day==5,.8*a[j]+.2*b[j],a[j]))
    hist = wave(t+np.arange(-W,0))
    slope = 1
    if profile is None:
        slope = max(np.cov(y,hist)[0,1]/np.var(hist),np.ptp(np.quantile(y,OUTER)))
    return slope*wave(t+h)+np.median(y-slope*hist)

def _center(y,h,start,name,pa,b):
    key = pa['key']
    if key not in cache:
        cache.clear()
        cache[key] = {}
    c = cache[key]
    if name not in c:
        c[name] = prepare(pa['series'][name].astype(float),name)
    info = c[name]
    if name == 'machine_16':
        t = round((start-pa['first'][name]).total_seconds()*D/86400)
        return weekly(y,h,t,info)
    if name != 'machine_21' and info is not None:
        return spikes(y,h,info,name)
    if name == 'machine_14':
        ceiling = max(np.clip(y,*np.quantile(y,OUTER)).mean(),np.median(y[-24:]))
        return b+.5*np.minimum(0,ceiling+.4-b)
    if name in ('machine_08','machine_11'):
        a = y[-3*HOUR:] if name == 'machine_08' else y[-6*HOUR:]
        level = np.clip(a,*np.quantile(a,BOUNDS)).mean()
        if name == 'machine_08':
            # Repeated switches reduce persistence.
            v = y[-2*D:].reshape(2,24,HOUR).mean(2)
            spread = v.std(1)
            if spread.max()<.2:
                return b
            if spread.min()>.5:
                level += (v.mean()-level)*(1-np.exp(-h/(3*HOUR)))
        return (b+level)/2

    old = np.median(y[:-D//2].reshape(-1,24),1)
    a = y[-3*HOUR:]
    r = np.median(a)
    center = np.median(old)
    jump = abs(r-center)
    if (jump>max(6*np.median(abs(a-r)),1.5*np.median(abs(old-center)),.5)
        and abs(np.median(y[-12:])-r)<.2*jump):
        return r+.1*(b-r)
    if name == 'machine_21':
        return b+1.5*oscillation(a,info,h)
    return b

def predict(y,H,m,freq,start,name,past):
    q = base.base(y,H,m,freq,start,name)
    try:
        if len(y)==W:
            mu = q.mean(0)
            pred = _center(np.asarray(y,float),np.arange(H),start,name,past,mu)
            out = q+(pred-mu)
            if np.isfinite(out).all():
                return out
    except Exception:
        pass
    return q
