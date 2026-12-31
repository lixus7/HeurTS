import datetime as dt
from functools import lru_cache
import numpy as np
import base

cache = {}

@lru_cache(366*2+31)
def calendar(d):
    w = d.weekday()
    m = d.month
    def since(month, day, weekday):
        z = dt.date(d.year, month, day)
        return (d-z).days + (z.weekday()-weekday)%7
    jan = since(1,21,0)
    mar = since(3,31,4)
    may = since(5,14,5)
    aug = since(8,26,2)
    dec = since(12,17,5)
    thanks = since(11,28,3)
    closed = (m==1 and (d.day==1 or d.day==2 and w==0)
              or 0 in (jan,since(2,21,0),mar,since(5,31,0),since(9,7,0))
              or m==7 and d.day==4 or m==11 and (d.day==11 or d.day==10 and w==4)
              or 0<=thanks<=1 or m==12 and d.day>=24)
    vac = jan<=0 or may>=0>aug or dec>=0 or -4<=mar<=0 or thanks==-1
    summer = since(6,21,0)>=0 and since(8,14,5)<0
    away = jan<=-3 or may>=0 and aug<-4 or dec>=0
    short = -6<=mar<=1 or -1<=thanks<=3
    exam = -may if may<0 else -dec
    return w, closed, vac, summer, 0<exam<=12, 0<exam<=5, away, short, aug, d.timetuple().tm_yday

def table(d,n):
    return np.array([calendar(d+dt.timedelta(j)) for j in range(n)]).T

def schedule(a,i,rate):
    w,off,vac,summ,exam,final,away,short,aug,day=a
    work=(w<5)&(off==0)
    scale=np.ones((len(w),24))
    if i==9:
        phase=np.select([~work,(summ>0)&(w<4),vac>0,final>0,exam>0],[0,2,0,4,3],1)
    else:
        phase=work
    if rate is not None:
        strength=vac+.25*exam
        if i==18:
            strength+=np.where(aug>=0,np.maximum(0,1-aug/14),0)
        if i==10:
            strength=away+.6*short+np.where(aug>=-4,.4*np.maximum(0,1-(aug+4)/14),0)
            phase=w<5
        scale+=(rate[(w>=5).astype(int)]-1)*strength[:,None]
    return phase,scale


def history(past,name,i):
    c=cache.setdefault(past['key'],{})
    if name in c:return c[name]
    x=past['series'][name].astype(float).reshape(-1,24)
    n=len(x)
    if 'dates' not in c:
        c['dates']=table(past['first'][name].date(),n+31)
    a=c['dates']
    w,off,vac,_,exam,_,away,short,_,day=a[:,:n]
    rate=None
    if i in (0,1,4,7,10,12,13,14,17,18,21):
        # Pair days by elapsed time, even across New Year.
        v=away if i==10 else vac
        keep=(off+exam==0)
        if i==10:keep&=short==0
        kernel=np.exp(-.5*(np.arange(1-n,n)/24)**2)
        def nearby(g):return np.convolve(kernel,g,'valid')
        rate=[]
        for g in (w<5,w>=5):
            u=g&keep&(v==1)
            t=g&keep&(v==0)
            rate.append(((u*nearby(t))@x)/((t*nearby(u))@x))
        rate=np.array(rate)
    phase,scale=schedule(a,i,rate)
    peak=np.median(x[phase[:n]==1,8:16]) if i==9 else None
    holiday=x[(w<5)&(off>0)&(day>2)&(day<350)].mean(0)
    a,phase=a[:,n-30:],phase.astype(int)
    same=a[0,:,None]==w
    wt=phase[n-30:,None]==phase[:n]
    # Lower Friday loads, but estimate recent changes from all workdays.
    if i==19:
        wt&=(a[0,:,None]==4)==(w==4)
    if i in (2,8,16,18):
        wt=wt*(1.+same)
    else:
        dist=abs(a[-1,:,None]-day)
        near=np.exp(-.5*(np.minimum(dist,366-dist)/28)**2)
        floor=.1 if i in (6,7,11,15,20) else .5
        wt=wt*(floor+near)*np.where(same,4.,1.)
    count=wt.sum(1)
    ref=(wt@(x/scale[:n]))/np.maximum(count[:,None],1e-9)
    c[name]=a,phase[n-30:],scale[n-30:],ref,peak,holiday
    return c[name]


def model(y,H,start,name,past):
    i=int(name[-3:])
    n=len(y)
    a,p,scale,curve,peak,holiday=history(past,name,i)
    j,h=divmod(np.arange(-n,H)+start.hour+30*24,24)
    phase=p[j]
    ratio=scale[j,h]
    y=y/ratio[:n]
    ref=curve[j,h]
    w,off,day=a[0,j],a[1,j]>0,a[-1,j]
    dow=w*24+h
    group=phase*24+h
    # Pool the same session, MWF/TTh, then the actual weekday.
    if i==9:
        idle=np.percentile(y,15)
        amp=np.select([phase==k for k in (1,2,3,4)],[1,.6,.4,.1])
        shape=np.select([(h>=8)&(h<16),(h>=16)&(h<18),(h==7)|((h>=18)&(h<21))],[1,.6,.15])
        prior=idle+(peak-idle)*amp*shape
        ref=np.where((ref>0)&(phase<3),(ref+prior)/2,prior)
        age=np.exp(np.arange(-n,0)/(24*24))
        for code,s in [(group,4),((2*phase+w%2)*24+h,.5),((7*phase+w)*24+h,1)]:
            idx=code[:n]
            size=code.max()+1
            ref=(np.bincount(idx,y*age,minlength=size)[code]+s*ref)/(np.bincount(idx,age,minlength=size)[code]+s)
        quiet=(phase==0)|(h<7)|(h>21)
        return np.where(quiet,idle+.15*(ref-idle),ref)[n:]

    # Filter dropouts only once the meter has recovered.
    age=np.exp(np.arange(-n,0)/(24*12))*(~off[:n])
    bad=(y<y.mean()/4)&(i==22)&(y[-1]>y.mean()/4)
    age[bad]=0
    def avg(code,r,weight=age):
        idx=code[:n]
        def total(v):return np.bincount(idx,v,minlength=168)[code]
        return total(weight*r)/np.maximum(total(weight),1e-9)
    if i in (4,5):
        ref[:]=0
    else:
        factor=y.mean()/max(ref[:n].mean(),1e-9)
        factor/=np.clip(factor,.75,1.25)
        ref*=factor
        holiday=holiday*factor
    r=y-ref[:n]
    center=avg(group,r)[:n]
    cap=2*avg(group,abs(r-center))[:n]+.04*y.std()
    clean=np.clip(r,center-cap,center+cap)
    pooled=avg(group,clean)
    exact=avg(dow,clean,np.sqrt(age))
    level=clean@age/age.sum()
    adj=.5*pooled+.25*(exact+level)
    if i in (3,8,11,15,17,19):
        adj=.5*(pooled+level)
    if i in (4,5,20):
        adj=.75*pooled+.25*exact
    if i in (0,13,18):
        adj=.25*pooled+.5*exact+.25*level
    if i in (6,7,16,23):
        adj=.25*pooled+.75*level
    if i in (6,7,10,12,13,15,19,22,23):
        adj-=.25*np.clip(level,-y.std(),y.std())*(1+(i==6))
    if i==21:
        adj=.5*(pooled+exact)
    ref+=adj
    if i!=10:
        work=.25 if i in (1,2,6,7,8,11,12,15,16) else 0.
        ref[off]=((1-work)*avg(group,y)+work*avg(dow,y))[off]
        if i in (4,12,20):
            active=off&(w<5)
            if i==4:
                active&=(day>2)&(day<350)
            ref[active]=holiday[h[active]]/ratio[active]
    r=y-ref[:n]
    r[bad]=0
    b=np.arange(H)
    level=r[-24:].mean()
    if i in (2,3,6,7,8,11,15,16,19,20):
        smooth=np.convolve(np.pad(r[-24:],2,'edge'),np.ones(5)/5,'valid')
        level=(smooth[b%24]+r[-6:].mean())/2
    slow=0
    if i in (0,1,17,18):
        slow=.5*np.median(r[h[:n]<6][-18:])
    sd=max(y.std(),1e-9)
    if i in (2,3,8,11,19):
        recent=r[-(48 if i in (8,19) else 72):].mean()
        slow=recent*np.clip(abs(recent)/sd,.4 if i in (2,8) else 0,1)
    # A shift in overnight load persists longer than daytime peaks.
    if i==16:
        slow=np.median(r[h[:n]<6][-18:])
        level=smooth[b%24]
    shift=slow+(level-slow)*np.exp(-b/(60 if i in (8,19) else 36))
    if i==19:shift*=np.exp(-b/(30*24))
    shift+=(r[-1]-np.ravel(level)[0])*np.exp(-(b+1)/4)
    if i==16:
        hot=np.maximum(r[-168:]-slow,0).reshape(7,24).mean(0)
        heat=np.convolve(np.pad(hot,2,'edge'),np.ones(5)/5,'valid')
        spike=np.clip((r[-24:].max()-slow)/sd,0,1)
        strength=min(1,r[-168:].var()/sd**2)
        shift+=heat[b%24]*strength**2*spike*np.exp(-b/168)
    return (ref[n:]+shift)*ratio[n:]


def predict(y,H,m,freq,start,name,past):
    b=base.base(y,H,m,freq,start,name)
    try:
        if past['key'] not in cache:cache.clear()
        i=int(name[-3:])
        if np.ptp(y)==0 or (i==3 and 3<=start.month<=10):return b
        p=model(np.asarray(y,float),H,start,name,past)
        weight=.5 if i in (1,3,4,14,17) else .9 if i in (12,18,20,21,22) else .75
        if i==8:
            weight=.25+.5*np.exp(-np.arange(H)/168)
        weight=1 if i==9 else weight*(1-.6*np.exp(-np.arange(H)/4))
        c=b.mean(0)
        t=np.maximum(0,c+weight*(p-c))
        width=np.minimum(1,t/np.maximum(c-b[0],1e-9))
        q=np.maximum(0,t+width*(b-c))
        if np.isfinite(q).all():return q
    except Exception:
        pass
    return b
