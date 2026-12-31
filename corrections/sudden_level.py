"""Persistence of level shifts and repeated high/low states."""
import numpy as np

STEP = QUIET = LIGHT = WEEK = DAY = True
P = np.arange(1, 10)/10


def gate(x):
    return np.minimum(1., np.maximum(0., x))


def retention(x, level, jump, length, h):
    # Six medians give outlier resistance and ~1/6-duration resolution.
    # Use three earlier blocks as the pre-jump baseline.
    b = max(1, length // 6)
    past = x[:-length]
    z = np.median(past[-(len(past)//b)*b:].reshape(-1, b), axis=1)
    j = np.arange(3, len(z)-6)
    u = np.median(np.array([z[j+i] for i in range(6)]), axis=0)
    shift = u - np.median(np.array([z[j-i] for i in range(1, 4)]), axis=0)
    # Pool only same-direction arrivals. Dwell times at high/low may differ.
    # Levels within one third of this jump get direct run counts below.
    tol = abs(jump)/3
    # Distant arrivals: quarter vote, ramp up from 1/3 to 2/3 of jump size.
    weight = .25*gate(3*shift/jump-1)*gate(abs(level-u)/tol-1)
    for i in range(6):
        weight *= gate(2-2*abs(z[j+i]-u)/tol)
    ix = np.flatnonzero(weight > 0)
    # One vote per transition, at most 128 events.
    if ix.size:
        ix = ix[np.r_[True, np.diff(ix)>3]][-128:]
    # Previously visited plateaus count even if their start was censored.
    edges = np.diff(np.r_[0, abs(z-level)<tol, 0])
    runs = np.flatnonzero(edges<0)-np.flatnonzero(edges>0)
    runs = runs[runs>=6]-6
    # Exponential dwell model: time at risk per exit. Add one prior exit
    # after one more length, up to four for well-established (8x6) runs.
    time = length * (1+3*gate(length/48)) + b*runs.sum()
    count = 1+len(runs)
    if len(ix):
        # Follow comparisons up to eight lengths to limit work.
        ids = j[ix,None]+6+np.arange(min(len(z),48))
        stay = abs(z[np.minimum(ids,len(z)-1)]-u[ix,None]) < tol
        survived = np.cumprod(stay & (ids<len(z)),1).sum(1)
        failed = (survived+j[ix]+6 < len(z)) & (survived<ids.shape[1])
        time += b*(weight[ix]@survived)
        count += weight[ix]@failed
    return np.exp(-h*count/time)


def step(x, q, m, ok):
    n = len(x)
    best = 0
    # Scan on a geometric grid, also include abrupt edges between grid points.
    # Leave three lengths before the break. Look back at most two cycles.
    # 24 half-octaves cover 8192 points. Add six edges over half an SD.
    stop = min(n//4, 2*m)
    edges = abs(np.diff(x[-stop-1:]))[::-1]
    grid = np.rint(6*2**(.5*np.arange(24))).astype(int)
    extra = np.flatnonzero(edges>.5)+1
    lengths = np.union1d(grid[grid<=stop],extra[extra>=6][:6])
    for length in lengths:
        tail = x[-length:]
        lo, v, hi = np.quantile(tail, [.25,.5,.75])
        # IQR with 1% SD floor. Require 3-6 widths of separation,
        # with most of the old observations outside two widths.
        width = hi-lo+.01
        old = x[-3*length:-length]
        jump = v-np.median(old)
        conf = gate(abs(jump)/width/3-1)
        if not conf:
            continue
        conf *= gate(3*(np.mean(abs(old-v)>2*width)-.5))
        # A smooth ramp also passes a test on separation alone.
        # 60th percentile tolerates repeated readings. A step with 6-12
        # widths of contrast can substitute for high-frequency variation.
        noise = np.quantile(abs(np.diff(tail)),.6)
        edge = gate(3*edges[length-1]/abs(jump)-1)
        sharp = edge*gate(abs(jump)/width/6-1)
        conf *= max(gate((noise/width-.2)*2),edge*gate(1-(hi-lo)/.01),sharp)
        # Check both the last eighth and drift across thirds. Up to
        # 1/8 of a sharp jump is allowed as extra within-state spread.
        spread = width + sharp*abs(jump)/8
        conf *= gate(1.5-abs(np.median(tail[-max(2,length//8):])-v)/spread)
        k = max(2,length//3)
        gap = abs(np.median(x[-length-k:-length])-np.median(tail[:k]))
        conf *= gate(3*gap/abs(jump)-1)
        conf *= gate(1.5-abs(np.median(tail[:k])-np.median(tail[-k:]))/spread)
        # Give full weight after 20 points (12 for a sharp edge).
        conf *= gate((length-4)/16 + .5*sharp)
        # Interpolation across a gap cannot certify a stable level.
        conf *= gate(1-5*(1-ok[-length:].mean()))
        if length*conf <= best:
            continue
        hist = x[:-length]
        # An outer quartile, preferably outer eighth, is unusual.
        rare = min(np.mean(hist<v+width), np.mean(hist>v-width))
        conf *= gate((.25-rare)/.125)
        # Discount clock-driven arrivals (e.g., a normal midday peak).
        offset = (-length)%m
        cycles = (len(hist)-offset)//m
        if conf and cycles>0:
            stop_at = len(hist)-offset
            prev = hist[stop_at-cycles*m:stop_at].reshape(-1,m)
            same = np.mean(abs(prev[:,-length:]-v)<abs(jump)/3)
            conf *= gate(2-8*same)
        if length*conf > best:
            best = length*conf
            state = length, v, jump, conf
    if best:
        length,v,jump,conf = state
        h = np.arange(1,q.shape[1]+1)
        prob = retention(x,v,jump,length,h)
        limit = abs(jump)/3
        local = np.clip(np.quantile(x[-length:],P),v-limit,v+limit)[:,None]
        # Keep the outer deciles on the return side for the old state.
        rank = P if jump>0 else 1-P
        # Smooth a hard assignment over +/- one decile. Fade below 25%.
        w = gate((prob+rank[:,None]-1)*5+.5) * gate(4*prob)
        q += conf*w*(local-q)
        q.sort(axis=0)


def quiet(x,q,m):
    # Recurrent quiet state interrupted by one-sided excursions.
    # 4 days for repetition, at most 8 weeks for drift. A mean/median
    # gap of .15-.32 SD and a 2-4x longer tail show marked skew.
    n = min(56,len(x)//m)
    if n<4:
        return
    center = np.median(x)
    sign = np.sign(center-x.mean())
    v = sign*(x-center)
    w = gate((abs(center-x.mean())-.15)*6)*gate((-v.min()/(v.max()+.01)-2)/2)
    if not w:
        return
    k = max(4,m//12)
    tail = v[-k:]
    level = np.median(tail)
    # Require a quiet last two hours (MAD under 1/3 SD), central
    # concentration, and no frequent clipping (1/8 to 1/4 at extreme).
    w *= gate(1+level)*gate(1-3*np.median(abs(tail-level)))
    w *= gate((.6-np.median(abs(v)))*4)*gate(2-8*np.mean(v==v.max()))
    if not w:
        return
    # Pool across one hour either side on matching weekdays if possible.
    length = min(m//2,q.shape[1])
    i = np.arange(length)
    a = v[-n*m:].reshape(n,m)
    if n>=14:
        a = a[-7::-7]
    rows = a[:,(i[:,None]+np.arange(-k//2,k//2+1))%m]
    target = np.quantile(rows,P,axis=(0,2))
    u = sign*(q[:,:length]-center)
    if sign<0:
        target = target[::-1]
    weight = .75*w*gate(1.5+u[4])*gate(2-4*i/m)
    q[:,:length] += sign*weight*np.maximum(target-u,0)


def light(x,q,m):
    # Short-day idea from round8/U5, with a different energy correction.
    # Brightness relative to a clear day. Only short, repeatable light arcs.
    n = len(x)//m
    if not 2<=n<21:
        return
    # 2 days to verify a repeat; fade during week 3. A quarter to half
    # at the floor, 0.5% twilight cutoff, 15-50% light and <20% mismatch.
    floor = x.min()
    span = np.ptp(x)
    z = (x[-n*m:].reshape(n,m)-floor)/span
    w = gate(4*((z==0).mean()-.25))*gate((21-n)/7)
    if not w:
        return
    on = z.max(0)>.005
    length = on.mean()
    if not .15<=length<.5:
        return
    clock = np.arange(m)/m
    mid = np.angle(on@np.exp(2j*np.pi*clock))/(2*np.pi)
    phase = np.clip(((clock-mid+.5)%1-.5)/length,-.5,.5)
    w *= gate(1-5*np.mean(on!=(abs(phase)<.5)))*gate((.5-length)*10)
    if not w:
        return
    arc = np.cos(np.pi*phase)
    energy = z.mean(1)/np.mean(arc**1.5)
    # Current level already accounts for dim days. Protect clear runs.
    w *= gate(5*(.85-energy.mean()))*gate(2*(np.sum(energy>.05)-1))
    i = np.arange(q.shape[1])
    t = i/m
    # With few samples borrow the mean profile, then shift to yesterday.
    seen = gate((n-2)/5)
    r = energy.mean()+seen*(energy[-1]-energy.mean())*np.exp(-t/7)
    # Half of the excess over 1/3 transmission, capped at 40%.
    # Energy uses an intermediate exponent between cosine and squared.
    out = q+(q-floor)*np.clip(.5*(r-1/3),-.4,.4)
    mu = q.mean(0)-floor
    bell = arc**2
    # Match projected energy over the observed forecast arc. Do not
    # extrapolate noon height from a short forecast entirely in the dark.
    if len(i)>=m:
        out += .5*seen*(mu[:m].mean()*bell[i%m]/bell.mean()-mu)
    elif bell[i].mean()>.05:
        out += .5*seen*(mu.mean()*bell[i]/bell[i].mean()-mu)
    out += .25*(1-seen)*(span*z.mean(0)[i%m]-mu)
    q += w*gate(4*t)*(np.maximum(floor,out)-q)


def week(x,q,m):
    # Adapted from round8/U4. Adjacent increments correlated .25-.58
    # filter out noise. Require day-level and clock SDs near 1/2 and 1/3.
    # A two-day low state. Pool days only if level and ramps agree.
    n = min(8,len(x)//(7*m))
    H = q.shape[1]
    if n<2 or H<=2*m:
        return
    a = x[-7*n*m:].reshape(n,7,m)
    b = a-a.mean(1,keepdims=True)
    v = np.diff(b.ravel())
    rho = v[1:]@v[:-1]/(v@v+1e-9)
    w = gate(3*(rho-.25))*gate(2*a.mean(2).std())*gate(3*a.mean((0,1)).std())
    if not w:
        return

    def pooled(values):
        c = np.r_[0,np.tile(values.ravel(),2).cumsum()]
        return (c[2*m:9*m]-c[:7*m])/(2*m*np.mean(abs(values))+1e-9)

    ramp = b-np.roll(b.reshape(n,-1),m//12,1).reshape(b.shape)
    ramp /= abs(ramp).mean((0,1))+.1*abs(ramp).mean()+1e-9
    # Cross products between distinct weeks suppress isolated drops.
    repeat = pooled(ramp.sum(0)**2-(ramp*ramp).sum(0))
    level = pooled(np.median(b,0))
    start = np.argmax(repeat-level)
    w *= gate(2*repeat[start])*gate(-2*level[start])
    if not w:
        return
    low = (np.arange(7*m)-start)%(7*m)<2*m
    contrast = (low-2/7).reshape(7,m)
    coef = (b*contrast).sum(1)/(contrast**2).sum(0)
    # Given that phase, can the other weeks predict the amplitude?
    test = (coef.sum(0)-coef)/(n-1)
    error = abs(b-contrast*test[:,None,:]).mean()
    w *= gate(5*(1-error/(abs(b).mean()+1e-9)))
    j = np.arange(H)
    p = q.mean(0)
    avg = np.bincount(j%m,p)/np.bincount(j%m)
    delta = (contrast*coef.mean(0)).ravel()[j%(7*m)]+avg[j%m]-p
    width = q[8]-q[0]
    q += w*(1.5/n)*gate((j+1)/m)*gate((H/m-2)/5)*np.clip(delta,-width,width)


def day(x,q,m):
    # Adapted from round8/U5. Four matching weeks for a median. Noise
    # floors (.01-.05 SD) guard nearly flat schedules and small denominators.
    # A whole day stepped away from the current weekly schedule.
    n = (len(x)//m-1)//7
    if n<4:
        return
    past = x[-(7*n+1)*m:-m].reshape(n,7,m)
    old = past[-4:]
    template = np.median(old,axis=0)
    diff = x[-m:]-template[0]
    noise = abs(np.diff(old,axis=0)).mean()+.03
    jump = diff.mean()
    ends = np.sign(jump)*np.array([diff[:m//4].mean(),diff[-(m//4):].mean()])
    w = gate(abs(jump)/noise-1)*gate(abs((x[-m:]-old[-1,0]).mean())/noise-1.5)
    w *= gate(2*ends.min()/(abs(jump)+1e-9)-.5)*gate(4*template.mean(0).std()-1)
    w *= gate(3*(abs(jump)/(abs(diff).mean()+.01)-.6))
    if not w:
        return
    # Exponential similarity bandwidth 1/4 of typical plus best distance;
    # inverse sqrt age discounts stale matches without discarding them.
    distance = abs(past[:,0]-x[-m:]).mean(1)
    weight = np.exp(-4*(distance-distance.min())/(noise+distance.min()))
    ref = np.average(past,axis=0,weights=weight/np.sqrt(np.arange(n,0,-1)))
    # Fit the observed shift as a mix of additive and proportional change.
    r = x[-m:]-ref[0]
    amp = ref-x.min()+.05
    base = amp[0].mean()
    z = amp[0]-base
    slope = (z*r).mean()/((z*z).mean()+.01)
    scale = gate(slope*base/r.mean()) if abs(r.mean())>.01 else 0.
    # Replay prior week-on-week changes at leads 1..3 days.
    d = np.diff(past.reshape(-1,m).mean(1).reshape(n,7),axis=0).ravel()
    keep = gate(1.5-np.mean([abs(d[i:]-d[:-i]).mean()/(abs(d[i:]).mean()+.01) for i in (1,2,3)]))
    i = np.arange(q.shape[1])
    t = (i+1)/m
    k = (i+m)%(7*m)
    gain = r.mean()*(keep+(1-keep)*np.exp(-t/4))
    target = ref.ravel()[k]+gain*(1+scale*(amp.ravel()[k]/base-1))
    shift = .75*w*gate(2*t)*np.exp(-t/7)*(target-q[4])
    width = q[8]-q[0]
    q += np.clip(shift+(P[:,None]-.5)*abs(shift),-width,width)


def adjust(y,q,H,m,freq):
    ok = np.isfinite(y)
    if not np.isfinite(q).all():
        fill = y[ok][-1] if ok.any() else 0.
        q = np.sort(np.where(np.isfinite(q),q,fill),axis=0)
    # At least twelve bins for two-hour features, 48 points for scale.
    # Seconds have no assumed daily alignment. Require 80% valid overall
    # and 90% for the daily/weekly templates. Standardize on history alone.
    if m<12 or not freq.endswith(('S','H','T')) or len(y)<48 or not H:
        return q
    if not ok[-1] or ok.mean()<.8:
        return q
    with np.errstate(all='ignore'):
        x = y if ok.all() else np.interp(np.arange(len(y)),np.flatnonzero(ok),y[ok])
        s = x.std()
        if not 0<s<np.inf or x.min()==x.max():
            return q
        mu = x.mean()
        x = (x-mu)/s
        z = (q-mu)/s
        p = z.copy()
        if not freq.endswith('S'):
            if QUIET and ok[-max(4,m//12):].mean()>=.8:
                quiet(x,p,m)
            if ok.mean()>=.9:
                if WEEK:
                    week(x,p,m)
                if DAY:
                    day(x,p,m)
                if LIGHT:
                    light(x,p,m)
        if STEP:
            step(x,p,m,ok)
        if np.array_equal(p,z) or not np.isfinite(p).all():
            return q
        out = p*s+mu
        if not np.isfinite(out).all():
            return q
        return np.sort(out,axis=0)
