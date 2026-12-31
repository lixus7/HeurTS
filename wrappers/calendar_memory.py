"""Series-local calendar adjustment for a decile forecaster.

The only cached objects are calendar calculations. Observations, fitted
effects and forecasts are never shared between calls.
"""
from calendar import monthrange
from datetime import date, datetime
from functools import lru_cache
import re

import numpy as np


@lru_cache(64)
def _steps(freq):
    match = re.fullmatch(r'(\d*)(MIN|T|H|D|S)', freq.upper())
    if not match:
        return 0
    seconds = int(match[1] or 1)*dict(MIN=60,T=60,H=3600,D=86400,S=1)[match[2]]
    return 86400//seconds if seconds and 86400%seconds==0 else 0


@lru_cache(128)
def _easter(year):
    """Gregorian Easter Sunday as a date ordinal."""
    a = year % 19
    b,c = divmod(year,100)
    h = (19*a + b - b//4 - (b-(b+8)//25+1)//3 + 15)%30
    l = (32 + 2*(b%4) + 2*(c//4) - h - c%4)%7
    t = h+l-7*((a+11*h+22*l)//451)+114
    return date(year,t//31,t%31+1).toordinal()


@lru_cache(4096)
def _month(year,month):
    return date(year,month,1).toordinal(),monthrange(year,month)[1]


@lru_cache(4096)
def _matches(first, length, years, weekdays=True):
    """[rule, target, year] ordinals. 0 denotes a nonexistent date."""
    result = np.zeros((4,length,years),dtype=int)
    for j in range(length):
        t = first+j
        d = date.fromordinal(t)
        a,n = _month(d.year,d.month)
        offset = t-_easter(d.year)
        for i in range(years):
            y = d.year-1-i
            if y<1:
                break
            b,k = _month(y,d.month)
            if d.day<=k:
                result[0,j,i] = b+d.day-1
            if -7<=offset<=7:
                result[3,j,i] = _easter(y)+offset
            if not weekdays:
                continue
            # Count forwards and backwards separately (e.g. last Monday).
            u = b+(t-b)%7+7*((t-a)//7)
            v = b+k-1-(b+k-1-t)%7-7*((a+n-1-t)//7)
            if u<b+k:
                result[1,j,i] = u
            if v>=b:
                result[2,j,i] = v
    return result


def _days(x,p,slot):
    """Complete days ending before the first predicted date."""
    n = (len(x)-slot)//p
    stop = len(x)-slot
    raw = x[stop-n*p:stop].reshape(n,p)
    if p==1:
        return raw,x[stop-n:stop]
    means = raw.mean(1)
    bad = ~np.isfinite(means)
    if bad.any():
        r = raw[bad]
        valid = np.isfinite(r)
        count = valid.sum(1)
        means[bad] = np.where(count>=.9*p,np.where(valid,r,0).sum(1)/np.maximum(count,1),np.nan)
    return raw,means


_WEEK = np.array([-21,-14,-7,7,14,21])


def _middle(x):
    """Median of a disposable finite 1-D array."""
    k = len(x)//2
    x.partition(k)
    return x[k] if len(x)%2 else .5*(x[k]+x[:k].max())


def _ordinary(y,index):
    """Same weekday in a six-week neighborhood, excluding the day itself."""
    ix = index[...,None]+_WEEK
    val = y[ix.clip(0,len(y)-1)]
    val[(ix<0)|(ix>=len(y))] = np.nan
    val.sort(axis=-1)
    if np.isfinite(val).all():
        return .5*(val[...,2]+val[...,3])
    cnt = np.isfinite(val).sum(axis=-1)
    rows = np.arange(cnt.size)
    a = val.reshape(-1,6)
    k = cnt.ravel()
    med = (a[rows,k//2]+a[rows,(k-1)//2])*.5
    med[k<3] = np.nan
    return med.reshape(cnt.shape)


def _annual(y,today,first,length,noise,level,rules,weak):
    # Use residuals relative to local scale, so growth changes the size of a
    # recurring event. A floor limits the leverage of nearly zero baselines.
    n = len(y)
    years = min(10,(n+40)//365)
    # Weekday-count matches were particularly noisy with just two years.
    weekdays = years>=3 and bool(rules.intersection(('nth','last')))
    idx = _matches(first,length,years,weekdays)-(today-n)
    valid = (idx>=0)&(idx<n)
    r = np.zeros_like(idx,dtype=float)
    past = idx[valid]
    normal = _ordinary(y,past)
    r[valid] = (y[past]-normal)/np.maximum(abs(normal),.35*level)
    valid &= np.isfinite(r)
    r[~valid] = 0.
    np.clip(r,-1,1.5,out=r)
    count = valid.sum(2)
    mean = r.sum(2)/np.maximum(count,1)
    # How close would predicting each year from all other years have been?
    loo = (abs(r-mean[:,:,None])*valid).sum(2)/np.maximum(count-1,1)
    size = abs(mean)
    agreement = np.where(count<2,.55,1-.65*loo/(size+noise))
    z = size/noise
    threshold = np.where(count==1,4.5,np.maximum(1.,2.1*np.sqrt(2/np.maximum(count,1))))
    for j in range(length):
        d = date.fromordinal(first+j)
        # A weekday count within six days of New Year or Christmas can
        # sample those dates in earlier years. Prefer fixed dates here.
        if (d.month==12 and d.day>=19) or (d.month==1 and d.day<=7):
            agreement[1:3,j] = 0.
        if (d.month,d.day) in ((12,25),(1,1)):
            threshold[0,j] = .25
            if count[0,j]==1:
                agreement[0,j] = .8
        elif d.month==12 and 23<=d.day<=31:
            threshold[0,j] *= .55
    threshold[3] *= .75
    threshold[1:3] = np.maximum(4.,threshold[1:3]*1.6)
    if weak:
        # Isolated local swings are common. Allow weaker evidence for
        # the two widely observed dates, but shrink even these effects.
        threshold = np.where(threshold<1,threshold,np.maximum(threshold,4.5))
        if np.nanmin(y)<0 or noise>.25:
            threshold = np.maximum(threshold,1.)
        agreement[count==1] *= .4
        agreement *= .8
    agreement[1:3][(count[1:3]<3)|(loo[1:3]>.55*size[1:3])] = 0
    strength = np.clip((z-threshold)/(1.2+.25*threshold),0,1)
    weight = np.maximum(agreement,0)*strength*(count/(count+.32))
    # Impose a separate consistency gate when two or more years exist.
    weight[(count>1)&(loo>size)] = 0
    for i,rule in enumerate(('date','nth','last','easter')):
        if rule not in rules:
            weight[i] = 0.
    # A single historical observation can match several rules. Never add
    # their effects together.
    choice = (weight*size).argmax(0)
    cols = np.arange(length)
    return (weight*mean)[choice,cols],idx[choice,cols],valid[choice,cols],weight[choice,cols]


def _end(y,today,first,length,noise,level):
    """Pool the last three days of different months at equal offsets."""
    effects = np.zeros(length)
    d = date.fromordinal(today)
    t = d.year*12+d.month-1-np.arange(1,min(37,len(y)//31))
    if len(t)<6:
        return effects
    ends = np.array([sum(_month(int(z//12),int(z%12+1)))-1 for z in t])
    for j in range(length):
        day = date.fromordinal(first+j)
        back = sum(_month(day.year,day.month))-1-(first+j)
        if back>2:
            continue
        idx = ends-back-today+len(y)
        idx = idx[(idx>=0)&(idx<len(y))]
        b = _ordinary(y,idx)
        r = (y[idx]-b)/np.maximum(abs(b),level*.35)
        r = r[np.isfinite(r)]
        if len(r)>=6:
            mu = np.median(r)
            if abs(mu)>max(.6*noise,2.5*r.std()/np.sqrt(len(r))):
                effects[j] = .65*np.clip(mu,-.8,1)
    return effects


def _sunday(raw,today,first,length):
    """A weekday-to-Sunday contrast, estimated from recent complete weeks."""
    n,p = raw.shape
    result = {}
    for j in range(length):
        day = date.fromordinal(first+j)
        if (day.month,day.day) not in ((12,25),(1,1)) or day.weekday()>=5:
            continue
        ix = n-7-(today-1)%7-7*np.arange(min(n//7-1,12))
        week = raw[ix[:,None]+np.arange(7)]
        week = week[np.isfinite(week).all((1,2))]
        if len(week)<5:
            continue
        diff = week[:,6]-week[:,:5].mean(1)
        delta = np.median(diff,axis=0)
        scale = np.mean(abs(diff-delta))
        if np.mean(abs(delta))>max(scale*.8,1e-6*np.mean(abs(week))):
            result[j] = .7*delta
    return result


def _coarse(x,H,freq,day,rules):
    if len(x)<10 or not np.isfinite(x).all() or x.min()<=0:
        return None
    if freq in ('MS','M','ME') and rules.intersection(('month','weekends')):
        # Fit sensitivity of monthly growth to the change in month length.
        v = day.year*12+day.month-1
        n = len(x)
        lengths = np.array([_month(k//12,k%12+1)[1] for k in range(v-n,v+H)])
        logdays = np.log(lengths)
        a = np.diff(logdays[:n])
        b = np.diff(np.log(x)).clip(-.3,.3)
        beta = (a@b)/(a@a+.01)
        if 'weekends' in rules:
            starts = np.array([_month(k//12,k%12+1)[0] for k in range(v-n,v+H)])
            weekend = (lengths//7)*2
            for extra in range(3):
                weekend += ((lengths%7>extra)&((starts-1+extra)%7>=5))
            frac = weekend/lengths
            a = np.diff(frac[:n])
            beta = a@(b-np.diff(logdays[:n]))/(a@a+.025)
            if abs(beta)>.3:
                return .45*np.clip(beta,-1,1)*(frac[n:]-2/7)
        if 'month' in rules and beta>.25 and np.median(abs(b))<.15:
            return .55*min(1,beta)*(logdays[n:]-np.log(365.25/12))
    if freq.split('-')[0]=='W' and 'week' in rules:
        # Weekly timestamps label week ends. Compare Christmas weeks to
        # the preceding four weeks in the same year.
        result = np.zeros(H)
        for yr in (day.year,day.year+1):
            idx = (date(yr,12,25).toordinal()-day.toordinal()+6)//7
            if 0<=idx<H:
                pos = [len(x)+(date(yr-i,12,25).toordinal()-day.toordinal()+6)//7
                       for i in range(1,min(11,yr))]
                v = [x[k]/np.median(x[k-4:k])-1 for k in pos if 4<=k<len(x)]
                if v and abs(np.mean(v))>max(.04,np.std(v)):
                    result[idx] = np.clip(np.mean(v),-.8,1)*len(v)/(len(v)+1)
        if result.any():
            return result
    return None


def _profile(raw,positions,level):
    """Departure of the intraday curve from a nearby ordinary weekday."""
    ix = positions[:,None]+_WEEK
    keep = ((ix>=0)&(ix<len(raw))).all(1)
    if not keep.any():
        return None
    normal = np.median(raw[ix[keep]],1)
    diff = raw[positions[keep]]-normal
    delta = (diff/np.maximum(abs(normal.mean(1,keepdims=True)),.35*level)).mean(0)
    if np.isfinite(delta).all():
        return delta-delta.mean()
    return None


def _limit(q,shift):
    """On weak weekly signals, trust tight predictive intervals more."""
    bound = .28*np.maximum(q[8]-q[0],0.)
    return np.clip(shift,-bound,bound)


def _run(predict,y,H,m,freq,start,rules):
    """Return the forecast and whether a target day was selected."""
    x = np.asarray(y,dtype=float)
    tail = x[-8192:]
    def base():
        return predict(tail,H,m,freq),False

    f = str(freq).upper()
    p = _steps(f)
    if not H or (p and len(x)<49*p):
        return base()
    if not p and not ((f in ('MS','M','ME') and rules.intersection(('month','weekends'))) or
                      (f.split('-')[0]=='W' and 'week' in rules)):
        return base()
    if not isinstance(start,date):
        start = datetime.fromisoformat(str(start))
    if not p:
        effect = _coarse(tail,H,f,start,rules)
        if effect is None:
            return base()
        q = predict(tail,H,m,freq)
        return q*(1+effect),True

    today = start.toordinal()
    slot = (getattr(start,'hour',0)*3600+getattr(start,'minute',0)*60+
            getattr(start,'second',0))*p//86400
    days = (H+slot+p-1)//p
    raw,daily = _days(x,p,slot)
    n = len(daily)
    recent = 14 if 'clean' in rules else 0
    sunday = {}
    if n<365 and 'sunday' in rules:
        sunday = _sunday(raw,today,today,days)
    if n<340 and 'end' not in rules and not sunday:
        return base()
    values = daily[np.isfinite(daily)]
    if len(values)<.8*n or values.min()==values.max():
        return base()
    level = _middle(abs(values))
    if level<=0:
        return base()
    diff = abs(daily[7:]-daily[:-7])
    noise = max(.005,_middle(diff[np.isfinite(diff)])/level)
    lag = abs(daily[1:]-daily[:-1])
    lag = lag[np.isfinite(lag)]
    weak = noise>.005 and (_middle(lag)<.9*noise*level or noise>.15)
    if weak and 'end' not in rules:
        recent = 0
        # A smooth series without a weekly cycle needs an isolated jump.
        # Intraday profiles can show weekends even with flat day totals.
        if not sunday and lag.max()<10*noise*level:
            if p==1 or not any(date.fromordinal(today+j).month in (1,12) for j in range(days)):
                return base()
    effect = np.zeros(days+recent)
    annual = n>=340 and bool(rules.intersection(('date','nth','last','easter')))
    if annual:
        effect,ix,valid,weight = _annual(daily,today,today-recent,len(effect),noise,level,rules,weak)
    if 'end' in rules:
        end = _end(daily,today,today-recent,len(effect),noise,level)
        effect = np.where(abs(end)>abs(effect),end,effect)
    if recent and effect[:recent].any():
        # Replace only confirmed departures in the recent context.
        for j in np.flatnonzero(effect[:recent]):
            i = n-recent+j
            ref = np.median(raw[i+_WEEK[:3]],axis=0)
            gap = raw[i].mean()-ref.mean()
            if abs(gap)>.5*noise*level and gap*effect[j]>0:
                lo = len(tail)-slot+(j-recent)*p
                if lo>=0:
                    if np.shares_memory(tail,x):
                        tail = tail.copy()
                    tail[lo:lo+p] = .2*raw[i]+.8*ref
    target = effect[recent:]
    if not target.any() and not sunday:
        return base()
    q = np.array(predict(tail,H,m,freq),dtype=float,copy=True)
    nonnegative = values.min()>=0 and np.nanmin(tail)>=0
    if p==1:
        cols = np.flatnonzero(target)
        med = q[4,cols]
        shift = target[cols]*(med if nonnegative else np.maximum(abs(med),.35*level))
        if weak:
            shift = _limit(q[:,cols],shift)
        q[:,cols] += shift
        for j,delta in sunday.items():
            if not target[j]:
                q[:,j] += delta[0]
        if nonnegative:
            selected = target!=0
            for j in sunday:
                selected[j] = True
            q[:,selected] = np.maximum(q[:,selected],0.)
        return q,True
    for j in sorted(set(np.flatnonzero(target)).union(sunday)):
        lo = j*p-slot
        sl = slice(max(0,lo),min(H,lo+p))
        part = slice(max(0,-lo),min(p,H-lo))
        if target[j]:
            med = q[4,sl]
            scale = max(abs(med.mean()),.35*level)
            shift = target[j]*(med if nonnegative else np.full_like(med,scale))
            k = j+recent
            if p>1 and annual and 'shape' in rules and weight[k]>0:
                profile = _profile(raw,ix[k,valid[k]],level)
                if profile is not None:
                    shift = .5*shift+.5*scale*(target[j]+weight[k]*profile[part])
        else:
            shift = sunday[j][part]
        if weak and target[j]:
            shift = _limit(q[:,sl],shift)
        q[:,sl] += shift
        if nonnegative:
            np.maximum(q[:,sl],0,out=q[:,sl])
    return q,True


_RULES = frozenset('date nth last easter sunday shape clean month'.split())


def forecast(predict, y, H, m, freq, start):
    """Predict deciles 0.1 through 0.9, with start at the first unseen step."""
    return _run(predict,y,H,m,freq,start,_RULES)[0]
