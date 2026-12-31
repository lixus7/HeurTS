import numpy as np

Q = np.arange(1,10)[:,None]*.1
eps = 1e-14

def med(x,axis=None):
    if axis is None:
        x = x.ravel()
    elif axis:
        x = x.T
    k = len(x)//2
    if len(x)%2:
        return np.partition(x,k,axis=0)[k]
    a = np.partition(x,(k-1,k),axis=0)
    return (a[k-1]+a[k])*.5

def quant(x):
    a = np.sort(x,axis=0)
    t = Q*(len(a)-1)
    i = t.astype(int)
    return a[i[:,0]]+(a[np.ceil(t[:,0]).astype(int)]-a[i[:,0]])*(t-i)

def cs(x):
    a = np.empty(len(x)+1)
    a[0] = 0
    np.cumsum(x,out=a[1:])
    return a

def smooth(x,k):
    if not k:
        return x
    a = np.concatenate((x[...,-k:],x,x[...,:k]),axis=-1).cumsum(-1)
    b = a[...,2*k:].copy()
    b[...,1:] -= a[...,:-2*k-1]
    return b/(2*k+1)

def periods(m,f):
    f = str(f).upper()
    u = f.lstrip('0123456789')
    a = int(f[:len(f)-len(u)] or 1)
    d = {'S':86400,'T':1440,'MIN':1440,'H':24}.get(u,0)//max(a,1)
    v = {'D':[7,365],'B':[5,260],'W':[52],'M':[12],'MS':[12],
         'Q':[4]}.get(u.split('-')[0],[])
    return sorted(set([int(m),d,7*d]+v)-{0,1}),d

def season(x,p):
    # All rows end at the same phase as the forecast origin.
    r = min(len(x)//p,40)
    a = x[-r*p:].reshape(r,p)
    k = p//14
    limit = None
    if r>=4:
        b = a-med(a,1)[:,None]
        c = med(b,0)
        e = b-c
        s = smooth(med(abs(e),0),k)*1.48
        s = .8*s+.2*s.mean()+eps
        out = abs(e)>4*s
        if out.mean()<.1:
            if out[-1,-1]:
                out.ravel()[np.flatnonzero(~out)[-1]+1:] = False
            if out.any():
                a[out] += (np.clip(e,-4*s,4*s)-e)[out]
            limit = 3*s
    l = a.mean(1)
    slope = np.empty_like(l)
    slope[0],slope[-1] = l[1]-l[0],l[-1]-l[-2]
    slope[1:-1] = (l[2:]-l[:-2])*.5
    b = a-l[:,None]-slope[:,None]*((np.arange(p)+.5)/p-.5)
    if limit is not None:
        c = med(b,0)
        b = c+np.clip(b-c,-limit,limit)
        b -= b.mean(1,keepdims=True)
    w = np.exp(np.arange(1-r,1)/12)
    w /= w.sum()
    z = w@w
    def shrink(t):
        h = w@t
        power = h@h
        err = z/(1-z)*max(0,w@np.einsum('ij,ij->i',t,t)-power)
        return h*max(0,1-2*err/(power+eps**2))
    if k:
        slow = smooth(b,k)
        return shrink(slow)+shrink(b-slow)
    return shrink(b)

def waves(x,H):
    n = min(len(x),1200)
    t = np.arange(n+H)/n
    j = np.arange(n)
    def high(a):
        k = len(a)//10
        l = np.maximum(j[:len(a)]-k,0)
        r = np.minimum(j[:len(a)]+k+1,len(a))
        s = cs(a)
        return a-(s[r]-s[l])/(r-l)
    def basis(f,u):
        a = f[:,None]*u
        return np.cos(a),np.sin(a)
    def fit(f,y,b):
        u = t[:len(y)]-.5
        c,s = basis(f,u)
        d = (b[1::2,None]*c-b[::2,None]*s)*u
        d /= np.sqrt(np.sum(d*d,1,keepdims=True)+eps**2)
        M = np.vstack((c,s,d))
        v = np.linalg.solve(M@M.T+1.e-5*np.eye(len(M)),M@y)
        a,g,h = v.reshape(3,-1)
        size = np.sqrt(np.sum(((g[:,None]*c-a[:,None]*s)*u)**2,1))
        return f+np.clip(h/(size+eps),-2,2),np.stack((a,g),1).ravel()
    def calc(f,b,u):
        c,s = basis(f,u-.5)
        return b[::2]@c+b[1::2]@s
    cut = 2*n//3
    y = high(x[-n:-n+cut])
    valid = high(x[-n:])[cut:]
    best = .15
    saved = None
    f = b = np.empty(0)
    e = y
    for i in range(10):
        power = abs(np.fft.rfft(e,4096))
        power[:int(4*4096/len(e))] = 0
        k = power.argmax()
        if power[k]**2 < 8*(e@e+eps**2):
            break
        f = np.append(f,k*(2*np.pi*n/4096))
        c,s = basis(f[-1:],t[:cut]-.5)
        b = np.append(b,2*np.vstack((c,s))@e/cut)
        f,b = fit(f,y,b)
        z = calc(f,b,t[:n])
        e = y-z[:cut]
        a = valid-z[cut:]
        gain = 1-a@a/(valid@valid+eps**2)
        if gain>best:
            best,saved = gain,(f,b)
        elif i+1 >= (len(saved[0]) if saved else 0)+2:
            break
    if saved is not None:
        f,b = saved
        y = high(x[-n:])
        for _ in range(2):
            f,b = fit(f,y,b)
        return calc(f,b,t)*min(1,best*2)

def similar(x,p,H):
    # A robust alternate estimate of the intraday shape.
    r = min(56,len(x)//p)
    a = x[-r*p:].reshape(r,p)
    a = a-a.mean(1,keepdims=True)
    lag = np.r_[1:15,21,28]
    lag = lag[lag<r]
    cost = np.array([abs(a[i:]-a[:-i]).mean(0) for i in lag])
    cost = smooth(cost,p//16)
    w = (.75*cost+.25*cost.mean(0)+eps)**-4
    j = np.arange(min(H,7*p))
    day = j//p
    ix = day-lag[:,None]
    ix = np.where(ix<0,ix,ix-7)
    v = a[ix,j%p]
    # Repeated days in the first week get one vote.
    good = (day<lag[:,None]) | (lag[:,None]+7>lag[-1])
    w = w[:,j%p]*good
    order = v.argsort(0)
    w = np.take_along_axis(w,order,0)
    w = (w/w.sum(0)).cumsum(0)
    w = np.clip((w-.25)*2,0,1)
    w[1:] -= w[:-1].copy()
    return np.resize((np.take_along_axis(v,order,0)*w).sum(0),H)

def physical(x,windows,means,h):
    # Fit variances of block contrasts by a positive mixture of
    # exponential covariances and independent walk increments.
    n = len(x)
    w = 2.**np.arange(int(np.log2(n/5))+1)
    s = cs(x)
    y = []
    for l in w.astype(int):
        d = (s[2*l:]+s[:-2*l]-2*s[l:-l])/l
        y.append(d@d/len(d))
    rho = np.r_[0,np.exp(-1/w)]
    def var(l):
        return (l*(1+rho)-2*rho*(1-rho**l)/(1-rho))/(1-rho)
    u = w[:,None]
    A = np.column_stack(((4*var(u)-var(2*u))/u**2,(2*w*w+1)/(3*w)))
    A /= np.array(y)[:,None]+eps**2
    A /= A.max(0)
    g = A.T@A
    b = A.sum(0)
    v = np.ones(len(b))
    for _ in range(32):
        v *= b/(g@v+eps)
    # Undo column scaling using the unit-lag row.
    v *= A[0]/np.r_[2*(1-rho),1]
    a = windows.astype(float)[:,None]
    S = var(a)@v[:-1]
    C = (S[:,None]+S-(var(abs(a-a.T)[...,None])@v[:-1]))/(2*a*a.T)
    l = np.minimum(a,a.T)
    C += v[-1]*(l-1)*(.5-(l+1)/(6*np.maximum(a,a.T)))
    C += np.eye(len(a))*(C.max()*1e-7+eps**2)
    # Ordinary kriging with unknown constant level.
    T = np.linalg.solve(C,np.column_stack((means,np.ones(len(a)))))
    mu = T[:,0].sum()/T[:,1].sum()
    k = ((T[:,0]-mu*T[:,1])@((1-rho**a)/a))*v[:-1]/(1-rho)
    return mu+(rho**h[:,None])@k

def fill(x,p):
    # Use local level plus phase, including for stretches of missing values.
    n = len(x)
    j = np.arange(n)
    ok = np.isfinite(x)
    k = max(4,p//2)
    l,r = np.maximum(j-k,0),np.minimum(j+k+1,n)
    a,b = cs(np.where(ok,x,0)),cs(ok)
    count = b[r]-b[l]
    level = (a[r]-a[l])/np.maximum(1,count)
    level = np.interp(j,j[count>0],level[count>0])
    phase = np.zeros(p)
    if p>1:
        t = np.full(((n+p-1)//p,p),np.nan)
        t.ravel()[:n] = x-level
        good = np.sum(np.isfinite(t),0)
        i = np.flatnonzero(good)
        t.sort(0)
        phase[i] = .5*(t[good[i]//2,i]+t[(good[i]-1)//2,i])
    return np.where(ok,x,level+phase[j%p])

def classic(x,p,h):
    n = len(x)
    mul = x.min()>0
    if p>1:
        r = min(n//p,12)
        a = x[-r*p:].reshape(r,p)
        l = a.mean(1,keepdims=True)
        b = a/l-1 if mul else a-l
        s = med(b,0)
        if mul:
            s = (s+1)/max(eps,1+s.mean())-1
        else:
            s -= s.mean()
        s *= max(0,1-np.mean((b-s)**2)/(r*np.mean(s*s)+eps))
        z = s[np.arange(-n,0)%p]
        x = x/np.maximum(1+z,.05) if mul else x-z
    alpha,beta,phi = [v.ravel() for v in np.meshgrid(
        [.12,.3,.55,.8,1.],[0,.04,.15,.4,.8],[.8,.92,.98,1.])]
    L = np.empty((n,len(phi)))
    B = np.empty_like(L)
    L[0],B[0] = x[0],0
    for i in range(1,n):
        d = phi*B[i-1]
        e = alpha*(x[i]-L[i-1]-d)
        L[i] = L[i-1]+d+e
        B[i] = d+beta*e
    F = np.cumsum(phi**h[:,None],0)
    loss = np.zeros_like(phi)
    for k in np.unique(np.linspace(1,min(len(h),n//3),8).round().astype(int)):
        loss += abs(x[k:,None]-L[:-k]-B[:-k]*F[k-1]).mean(0)
    w = ((loss.min()+eps)/(loss+eps))**6
    y = (L[-1]+F*B[-1])@(w/w.sum())
    if p>1:
        z = s[(h-1)%p]
        y = y*(1+z) if mul else y+z
    return y

def levels(x,p,H,obs,lags,scale,emp):
    n = len(x)
    h = np.arange(1,H+1)
    def delta(l):
        return abs(x[l:]-x[:-l]).mean()
    l = min(H,n//4)
    drift = np.clip((delta(2*l)/(delta(l)+eps)-1)/.42,0,1)
    drift += (.75-drift)*max(0,1-n/120)
    noise = min(1,(delta(1)/(delta(min(13,n//3))+eps))**2)
    block = max(5,p)
    mid = np.pad(x,((-n)%block,0),mode='edge').reshape(-1,block)
    base = np.repeat(med(mid,1),block)[-n:]
    z = med(base)
    def cap(a,k):
        u = k*(1.48*med(abs(a))+.1*abs(a).mean()+eps)/(1.05-drift)
        return np.clip(a,-u,u)
    robust = z+cap(base-z,1.5)+cap(x-base,1)
    raw,cen = cs(x),cs(robust)
    w = 3**np.arange(int(np.log(n/2)/np.log(3))+1)
    windows = np.append(w,n)
    # Rows correspond to every possible origin, indexed by prefix length.
    t = np.arange(1,n+1)
    means = np.empty((n+1,len(windows)),order='F')
    for i,k in enumerate(windows):
        a = raw if k<block else cen
        means[1:k,i] = a[1:k]/t[:k-1]
        means[k:,i] = (a[k:]-a[:-k])/k
    means[0] = means[1]
    contrasts = np.ascontiguousarray(means[:,:-1]-means[:,1:])
    def design(t,j):
        cols = [contrasts[t]]
        for k in lags:
            i = j-((j-t)//k+1)*k
            end = np.minimum(t,i+1+min(k,block)//2)
            start = np.maximum(0,end-min(k,block))
            end = np.maximum(1,end)
            v = x[i]-(raw[end]-raw[start])/(end-start)
            cols.append(np.where(i>=0,v,0)[:,None])
        return np.hstack(cols)
    X = design(np.full(H,n),n+h-1)
    # Local volatility on a phase-adjusted scale.
    u = max(16,min(block,96))
    dv = abs(np.diff(x,prepend=x[0]))/scale[:n]
    a = cs(dv)
    v = (a[1:]-a[np.maximum(0,t-u)])/np.minimum(t,u)
    vol = np.sqrt((v+.5*v.mean()+eps)/(1.5*v.mean()+eps))
    vol = np.r_[1.,np.clip(vol,.5,2.5)]
    shrink = (1-noise**w + drift*(noise**w-noise/w))*(1-(1-drift)*w/n)
    prior = (drift+(1-drift)*np.exp(-h[:,None]/(2.5*w)))*shrink
    pred = means[n,-1]+(X[:,:len(w)]*prior).sum(1)
    # One batch of origins across all lead-time bands.
    lo = np.array([1]+[2*3**i for i in range(8) if 2*3**i<=H])
    hi = np.append(lo[1:]-1,H)
    bands = (lo+hi)*.5
    # Keep enough observed targets without collapsing short histories to lag 1.
    usable = obs[-min(250,2*len(obs)//3)]
    mx = np.minimum(hi,max(1,min(n//3,usable)))
    mn = np.where(mx<lo,np.maximum(1,mx//2),lo)
    first = obs.searchsorted(mx+n//12)
    first = np.where(first+250>len(obs),obs.searchsorted(mx),first)
    size = len(obs)-first
    count = min(320,size.min())
    i = np.arange(count)
    f = 1-(1-(i+.5)/count)**1.6
    j = obs[first[:,None]+i+np.rint((size-count)[:,None]*f).astype(int)]
    r = mn[:,None]+((i*.618034%1)*(mx-mn+1)[:,None]).astype(int)
    t = j-r+1
    D = design(t.ravel(),j.ravel()).reshape(len(lo),count,-1)
    resid = x[j]-means[t,-1]-np.einsum('ijk,ijk->ij',D[:,:,:len(w)],prior[r-1])
    # Ridge centered on the duration prior, then one robust reweight.
    dist = r.mean(1)
    eff = np.minimum(np.append(w,lags),dist[:,None])/size[:,None]
    mag = abs(resid).mean(1,keepdims=True)+eps
    reg = np.einsum('ijk,ijk->ik',D,D)*.04+mag**2*(.04+12*eff)*count
    wt = np.minimum(1,2*mag/(abs(resid)+eps))
    for it in range(2):
        A = (D*wt[:,:,None]).transpose(0,2,1)
        G = A@D
        G.reshape(len(lo),-1)[:,::D.shape[2]+1] += reg+eps**2
        coef = np.linalg.solve(G,A@resid[:,:,None])[:,:,0]
        e = resid-np.einsum('ijk,ik->ij',D,coef)
        if not it:
            wt = 1/(.45+abs(e)/(abs(e).mean(1,keepdims=True)+eps))
    v = scale[j]*(1+(vol[t]-1)*np.exp(-r/(3*u)))
    q = quant((e/v).T)
    width = 1+np.minimum(.3,3/count+.6*p/n+.18*np.sqrt(mx/n))
    q = width*(q-q[4])+q[4]*np.minimum(.9,size/(10*mx))
    mix = np.zeros(len(lo))
    if emp is not None:
        start,ref,actual = emp
        k,b = np.nonzero(j>=start)
        target = j[k,b]
        def score(d):
            return np.bincount(k,(d*(Q-(d<0))).sum(0),minlength=len(lo))
        s1 = score(e[k,b]-v[k,b]*q[:,k])
        s2 = score(actual[target]-ref[:,target%p])
        mix = np.where(np.bincount(k,minlength=len(lo))>=5,
                       np.clip(.4+3*(s1-s2)/(s1+s2+eps),0,.8),0)
    q *= np.where(mx<lo,(bands/dist)**(.45*drift),1)
    def interp(a):
        return np.array([np.interp(h,bands,row) for row in a])
    pred += np.einsum('ij,ji->i',X,interp(coef.T))
    if n>200:
        alt = physical(x,windows,means[n],h)
        i = (h-1)//p
        diff = np.bincount(i,alt-pred)/np.bincount(i)
        pred += diff[i]*h/(h+n/4)*min(1,(n-200)/200)
    v = scale[n:]*(1+(vol[n]-1)*np.exp(-h/(3*u)))
    return pred+v*interp(q), np.interp(h,bands,mix)

def forecast(x,obs,H,m,freq,nonneg):
    n = len(x)
    ps,day = periods(m,freq)
    ps = [k for k in ps if 2*k<=n]
    p = day if day in ps else (ps[0] if ps else 1)
    transform = 0
    if nonneg and len(obs)>=80:
        low,mid,high = np.quantile(x[obs],[.05,.5,.95])
        if high>1.5*low:
            transform = max(mid,high*.15,eps)
            x = np.arcsinh(x/transform)
    if n!=len(obs):
        x = fill(x,p)
        if nonneg:
            x = np.maximum(x,0)
    raw = x.copy()
    j = np.arange(-n,H)
    shape = np.zeros(n+H)
    longer = np.zeros_like(shape)
    daily = weekly = 0.
    calendar = np.zeros(n+H)
    for k in ps:
        template = season(x,k)
        if k==day:
            daily = template@template/k
        if k==7*day:
            weekly = template@template/k
        comp = template[j%k]
        if k==day or k==7*day:
            calendar += comp
        x -= comp[:n]
        shape += comp
        if k>p:
            longer += comp
    if n>=240:
        wave = waves(x,H)
        if wave is not None:
            shape[-len(wave):] += wave
            longer[-len(wave):] += wave
            x[-(len(wave)-H):] -= wave[:-H]
    scale = np.ones(n+H)
    if p>1 and n>=4*p:
        r = min(28,n//p)
        a = x[-r*p:].reshape(r,p)
        v = smooth(abs(a-med(a,0)).mean(0),p//16)
        scale = (1+(v-v.mean())/(v.mean()+eps)*r/(r+4))[j%p]
    emp = None
    if n>=5*p:
        r = min(n//p,28 if p>1 else 96)
        actual = raw-longer[:n]
        a = actual[-r*p:].reshape(r,p)
        def dist(a):
            if p>=16:
                a = np.vstack((a,np.roll(a,1,1),np.roll(a,-1,1)))
            return quant(a)
        emp = (n-(r-r//2)*p,dist(a[:r//2]),actual)
        direct = dist(a)[:,j[n:]%p]+longer[n:]
    out,mix = levels(x,p,H,obs,ps,scale,emp)
    out += shape[n:]
    if p==day and daily and weekly:
        b = similar(x+calendar[:n],p,H)
        strength = np.sqrt(min(daily,weekly))
        weekly_shape = calendar[n-7*p:n].reshape(7,p)
        centered = weekly_shape-weekly_shape.mean(1,keepdims=True)
        out += .5*strength/(strength+np.std(x)+eps)*(b-np.resize(centered,H))
    if emp is not None:
        out += mix*(direct-out)
    if transform:
        out = transform*np.sinh(np.clip(out,0,raw.max()+1))
        raw = transform*np.sinh(raw)
    if n<250:
        c = classic(raw,p,np.arange(1,H+1))
        out += .4*min(1,(250-n)/100)*(c-out[4])
    # A discrete atom at zero can be lost when averaging quantiles.
    if nonneg and n>=5*p and np.any(raw==0):
        r = min(n//p,28 if p>1 else 96)
        a = raw[-r*p:].reshape(r,p)
        recent = (a[-max(2,r//4):]==0).mean()
        mass = ((a==0).sum(0)+4*recent)/(r+4)
        gate = np.clip(1+(Q-mass[j[n:]%p])*np.sqrt(r),0,1)
        positive = raw[raw>0]
        if len(positive):
            gate = np.maximum(gate,np.clip(2*out/(med(positive)+eps)-1,0,1))
            out *= gate
    return out

def predict(y,H,m,freq):
    y = np.asarray(y,dtype=float)
    obs = np.flatnonzero(np.isfinite(y))
    if not len(obs):
        return np.zeros((9,H))
    a = y[obs]
    lo,hi = a.min(),a.max()
    if lo==hi:
        return np.full((9,H),lo)
    unit = max(abs(lo),abs(hi))
    with np.errstate(all='ignore'):
        # A single huge observation must not erase the rest in floating point.
        b = abs(a)
        k = int(.95*(len(b)-1))
        typical = np.partition(b,k)[k]
        if not typical:
            typical = np.partition(b[b>0],np.count_nonzero(b)//2)[np.count_nonzero(b)//2]
        if unit>100*typical>0:
            unit = typical
            x = np.clip(y/unit,-100,100)
        else:
            x = y/unit
        x[~np.isfinite(y)] = np.nan
        bottom,top = np.nanmin(x),np.nanmax(x)
        if len(obs)<4:
            out = np.tile(np.quantile(x[obs],Q[:,0])[:,None],(1,H))
        else:
            out = forecast(x,obs,H,m,freq,lo>=0)
        span = 2*(top-bottom)
        out = np.clip(out,0 if lo>=0 else bottom-span,top+span)
        return np.sort(np.nan_to_num(out*unit,nan=a[-1]),axis=0)
