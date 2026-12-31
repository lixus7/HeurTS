import datetime
import numpy as np
from scipy.ndimage import uniform_filter1d as avg, maximum_filter1d as top
import base

D=24*6
Q=np.arange(1,10)/10
cache={}


def clean(y):
    ok=y>-100
    return np.interp(np.arange(len(y)),np.flatnonzero(ok),y[ok])


def sun(start,t):
    pos=base.CARD['short wave downward radiation (W/m2)']['sun']
    return base._A._sunlight(start-datetime.timedelta(hours=1),600,t-1,*pos)


def light(y,t,start,kind):
    n=len(y)
    g=sun(start,np.arange(t[0]-18,t[-1]+1+18))
    edge=np.lib.stride_tricks.sliding_window_view(g,n)[:2*18+1]
    i=np.argmin(((edge>0)!=(y>0)).sum(1)+(np.arange(-18,18+1)/10)**2)
    s=g[i:i+len(t)]
    prior=500*(1+s.max()/2)*(1 if kind=='short' else 5/2 if kind=='maximum' else 2)
    s=s*(s/(3/4*s.max()))**.15
    v=s[:n]
    level=(2*prior+(y@v)/(v@v))/3
    w=np.exp(t[:n]/12)*v
    now=(w@y+level/100)/(w@v+1/100)
    p=level+(now-level)*np.exp(-(t[n:]+1)/48)
    high=v>v.max()/4
    q=np.quantile(y[high]/v[high],Q)
    return s[n:]*np.maximum(0,p+(q-q.mean())[:,None])


def rain(y,h):
    a=(y[-1]+y[-3:].mean())/2
    r=min(a,.3)+max(0,a-.3)*np.exp(-h/3)
    p=np.mean(y[-3:]>0)
    p=p*np.exp(-h/(6+12*p))
    q=r*np.maximum(0,2*(Q[:,None]+p-1)/np.maximum(p,.0001))
    return np.round(q,1)


def climate(name,d):
    days=np.r_[d[::D],d[-1]+1/D]
    z=base._A._season(base.CARD[name]['months'],days)
    return base.SCALE[name][0],np.interp(d,days,z)


def clock(d,start):
    # June shift
    return d*D+8*(d>=datetime.date(start.year,6,1).timetuple().tm_yday-1)


def state(x,name,start,t,i):
    d=base._A._doy(start,600,t)
    u=clock(d,start)
    ph=u*2*np.pi/D
    kind=name.split()[0]
    mu,z=climate(name,d)
    peak=np.cos(2*np.pi*d/365)
    b=None
    if 'direction' in name:
        m=190+0*d
    elif kind in ('actual','dew','specific') or 'concentration' in name:
        m=mu+(z if kind=='dew' else 2*z)
        m-=.5*z/max(abs(base.CARD[name]['months']))*np.cos(ph-4)*(1 if kind=='dew' else m/12)
    else:
        wind='wind' in name
        j=np.r_[t[0]+u[0]-d[0]*D+np.arange(-2*D,0),u-d*D+t]
        s=np.interp(j,j[::3],sun(start,j[::3]))
        w=np.exp(-np.arange(2*D)/(6 if wind else 5*6))
        v=np.convolve(s,w/w.sum(),'valid')[1:]
        if t[0]<0:
            v-=v[:len(x)].mean()
            peak=np.full(len(t),s.max())
            span=np.ptp(v[:len(x)])
        else:
            v-=avg(v,D)
            peak=top(s[2*D:],D)
            span=top(v,D)+top(-v,D)
        if wind:
            m=mu*np.exp(2*z)*9/10+(4 if kind=='maximum' else 5/2)*v
        else:
            a=1
            if kind=='saturation':
                mu,z=climate('air temperature (degC)',d)
                x=np.log(x/6.112)
                x=243.12*x/(17.62-x)
            if kind=='relative':mu,z,a=mu+4,z*3/2,-4
            if 'density' in name:a=-4
            if kind=='logger':a=6/5
            if kind=='water':
                x=np.sqrt(x)
                mu,z,a=2,2*z,1/4
            if kind not in ('relative','water'):mu-=a
            r=3/4*peak**2
            c=((1-r)*2*v/span+r*np.cos(ph-4))*np.minimum(9/2,1+6*peak**2)
            m=mu+z+a*c
            b=c/8
    e=x-m[:len(x)]
    f=[e[i]]+[e[i]-avg(e,l)[i-l] for l in (6,24,D//2,D)]
    if 'direction' in name:
        a=np.deg2rad(x[i])
        f[1:3]=np.sin(a),np.cos(a)
    vol=np.sqrt(abs(avg(np.diff(x,prepend=x[0])**2,24)[i-12]))
    f.extend([vol,np.sin(ph[i]),np.cos(ph[i]),peak[i]])
    return m,e,np.asarray(f),b


def analog(y,name,start,t,H,store,past):
    if name not in store:
        x=clean(past['series'][name])
        i=np.arange(2*D,len(x)-5*D,3)
        _,z,f,_=state(x,name,past['first'][name],np.arange(len(x)),i)
        store[name]=z,i,f,f.std(1) if len(i) else None
    z,i,f,sd=store[name]
    m,e,g,u=state(y,name,start,t,len(y)-1)
    p=0
    if len(i) and sd.min()>0:
        dist=np.sum(((f-g[:,None])/sd[:,None])**2,0)
        j=np.argsort(dist)[:2*D]
        w=np.exp(-4*dist[j]/dist[j[-1]])
        w/=w.sum()
        h=np.arange(1,H+1)
        p=w@z[i[j,None]+h]+(e[-1]-w@z[i[j]])*np.exp(-h/D)
    return m,e,u,p,np.clip((len(i)*3/D-36)/100,0,1)


def gp(e,H,k,noise,u=None):
    # l<0: Matern 3/2
    n=len(e)
    var,obs,blocks=[],[],[]
    for l,a,*daily in k:
        blocks.append((len(var),l))
        obs.append(u if daily else np.ones(n+H))
        var.append(a)
        if l<0:
            obs.append(np.zeros(n+H))
            var.append(a)
    W=np.array(obs).T
    P=C=np.diag(var)
    x=np.zeros(len(P))
    for step,idx in [(6,range(0,n-12+1,6)),(1,range(n-12+1,n))]:
        A=np.eye(len(x))
        for j,l in blocks:
            z=step/(6*abs(l)) if l else 0
            if l<0:
                A[j:j+2,j:j+2]=np.exp(-z)*np.array([[1+z,z],[-z,1-z]])
            else:
                A[j,j]=np.exp(-z)
        for i in idx:
            x=A@x
            C=P+A@(C-P)@A.T
            a=C@W[i]
            g=a/(a@W[i]+noise)
            x+=g*(e[i]-W[i]@x)
            C-=np.outer(g,a)
    p=0
    for j,l in blocks:
        z=np.arange(1,H+1)/(6*abs(l)) if l else 0
        v=x[j]+z*(x[j]+x[j+1]) if l<0 else x[j]
        p+=W[n:,j]*np.exp(-z)*v
    return p


def adjust(y,H,start,name,q,past,store):
    n=len(y)
    t=np.arange(-n,H)
    h=(t[n:]+1)/D
    kind=name.split()[0]
    if 'radiation' in name:
        r=light(y,t,start,kind)
        w=.5 if kind=='maximum' else 3/4
        return np.where(r[-1]>0,w*r+(1-w)*q,0)
    if 'rain' in name:
        if kind=='duration':return q
        w=min(1,2*np.mean(y[-D:]>0))
        return w*rain(y,h*D)+(1-w)*q
    if 'air pressure' in name:
        d=base._A._doy(start,600,t)
        ph=clock(d,start)*2*np.pi/D
        m=base.SCALE[name][0]+.5*np.sin(ph)+.3*np.cos(2*ph+np.pi/3)
        if name not in store:
            x=past['series'][name]
            store[name]=np.var(x[6:]-x[:-6])
        v=store[name]
        e=y-m[:n]
        a=np.mean((e[-D//2:]-e[-D//2-6:-6])**2)
        r=gp(e,H,[(-48,3/5),(-12,2/5),(-1,5*.0001)],.0001)
        r+=(e[-1]-e[-1-24])*h*np.exp(1-h)*(2*v/(v+a)-.5)
        wt=3/4+np.exp(-2*h)/4
    else:
        m,e,u,p,s=analog(y,name,start,t,H,store,past)
        noise=1/500
        wt=3/4
        if u is not None:
            if kind in ('relative','water'):
                s/=3
                wt=.5+.3*np.exp(-2*h)
                wt/=1+2*np.mean(y>=100 if kind=='relative' else y<=0)
                k=[(18,4/5),(3,1/5)]
            else:
                k=[(-18,2/5),(36,3/5)]
                wt=1/3+.5*np.exp(-h)
            k.extend([(0,.15),(0,.5,1),(24,1,1)])
            # Trust repeatable days
            wt*=min(1,np.mean((y[D:]-y[:-D])**2)/(np.var(y)+.0001))
        elif 'direction' in name:
            noise=.3
            k=[(0,.1),(12,.5),(.5,1/4)]
            wt=.5*np.exp(-h)
        elif 'wind' in name:
            noise=.12
            k=[(0,.1),(24,.5),(3,.3)]
        else:
            wt=.5+.3*np.exp(-h)
            s*=2/3
            k=[(-24,1/3),(24,2/3),(0,1/5)]
        r=gp(e,H,k,noise,u)
        r+=s*3/4*np.exp(-h)*(p-r)
    r+=m[n:]
    if kind=='saturation':r=6.112*np.exp(17.62*r/(243.12+r))
    if 'deficit' in name:r=np.maximum(r,0)**2
    out=q+wt*(r-q.mean(0))
    if kind=='relative':return np.clip(out,0,100)
    if 'direction' in name:return np.clip(out,0,360)
    return out if kind in ('dew','air','potential','logger') else np.maximum(0,out)


def predict(y,H,m,freq,start,name,past):
    q=None
    try:
        key=past['key']
        if key not in cache:
            cache.clear()
            cache[key]={}
        if 'rain' in name and not np.any(y[-6:]):
            return np.zeros((9,H))
        q=base.base(y,H,m,freq,start,name)
        if 'carbon' in name:return q
        r=adjust(clean(y),H,start,name,q,past,cache[key])
        if r.shape==(9,H) and np.isfinite(r).all() and (np.diff(r,axis=0)>=0).all():
            return r
    except Exception:
        pass
    return q if q is not None else base.base(y,H,m,freq,start,name)
