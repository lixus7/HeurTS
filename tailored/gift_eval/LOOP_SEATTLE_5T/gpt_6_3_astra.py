import datetime as dt
import numpy as np
import base


def quant(x, w):
    # Integrate the empirical quantile function over a narrow band of ranks.
    h = len(x)
    bins = np.arange(h)[:, None]*200 + (2*x+.5).astype(int).clip(0, 199)
    b = np.bincount(bins.ravel(), w.ravel(), minlength=h*200).reshape(h, 200)
    s = b.cumsum(1)
    v = (b*(np.arange(200)/2)).cumsum(1)
    p = (np.arange(1, 10)[:, None]/10 + np.array([-.08, .08])).ravel()
    out = np.array([np.interp(p*t[-1], t, a) for t, a in zip(s, v)])
    return (out[:, 1::2]-out[:, ::2]).T / (s[:, -1]*.16)


def calendar(t):
    # Reference weekday, fraction of Saturday traffic, major holiday flag.
    d = t.month*100+t.day
    k = t.weekday()
    if d in (907, 1126, 1225):  # major holiday
        return 6, 0, 1
    if d in (1127, 1224):
        return 5, 0, 0
    if d == 1125:
        return 4, 0, 0
    if d in (1111, 1221, 1222, 1223):
        return k, .35, 0
    if 1228 <= d <= 1231:
        return k, .7, 0
    return k, 0, 0


def profile(y, H, start):
    """Match the local clock and traffic pattern over the last four weeks."""
    off = start.hour*12 + start.minute//5
    days = np.array([calendar(start+dt.timedelta(days=i)) for i in range(-30, 5)])
    h = np.arange(H)[:, None]
    hour = (off+h)%288 / 12
    past = h%288 - np.arange(1, 29)*288
    k, mix, holiday = days[30+(off+h)//288].transpose(2, 0, 1)
    j, partial, _ = days[30+(off+past)//288].transpose(2, 0, 1)
    afternoon = (hour >= 10) & (hour < 20)
    work = np.where(afternoon, np.exp(-.6*abs(k-j)), .8)
    work = np.where((k == 4) | (j == 4), np.where(afternoon, .2, .4), work)
    w = np.where((k < 5) & (j < 5), work, .15*((k >= 5) & (j >= 5)))
    # The hours after Sunday evening have lighter traffic than other
    # weekday nights. Saturday is also informative during these hours.
    monday = (k == 0) | (j == 0)
    w = np.where((hour < 5) & monday, np.where((k == 5) | (j == 5), .4, .25), w)
    w = np.where(k == j, 1., w)
    # School breaks and working days between holidays retain some commuting.
    if mix.any():
        sat = np.where(j == 5, 1., .2*(j == 6))
        f = mix*np.where(afternoon, .8, 1.)
        w = (1-f)*w/w.sum(1, keepdims=True) + f*sat/sat.sum(1, keepdims=True)
        w /= w.max(1, keepdims=True)
    w *= (1-partial)*np.exp(past/np.where(k < 5, 28*288, 56*288))
    v = np.arange(-6, 7)
    width = np.where(k >= 5, 3.5, 2.25)
    idx = past[:, :, None] + v
    g = w[:, :, None]*np.exp(-.5*(v/width[:, :, None])**2)
    g *= (idx < 0) & (idx >= -len(y))
    x = y[idx.clip(-len(y), -1)]
    q = quant(x.reshape(H, -1), g.reshape(H, -1))
    return q, w, holiday.T*((hour.T >= 9) & (hour.T < 21))


def now(y, q, w):
    """Condition the next four hours on similar recent speed trajectories."""
    H = min(48, q.shape[1])
    h = np.arange(1, H+1)[:, None]
    a = np.arange(-24, 25)
    idx = (a - 288*np.arange(1, 29)[:, None]).ravel()
    dev = y[-1]-y[idx-1]
    dif = y[-6:-1].mean()-sum(y[idx-k] for k in range(2, 7))/5
    noise = 1 + np.median(abs(np.diff(y)))
    speed = (dev**2 + .6*dif**2)/noise**2
    tau = 2.5+14/h
    weight = np.repeat(w[0]+.02, len(a))
    g = np.exp(-.5*(np.tile(a, 28)/tau)**2)*weight
    g /= (1+speed/(2+h*.5))**2
    x = y[idx+h-1]+(.55*dev+.25*dif)*np.exp(-h/5)
    u = quant(x, g)
    q[:, :H] += (u-q[:, :H])*np.exp(-h.T/60)
    return q


def adjust(y):
    free = np.quantile(y[-28*288:].reshape(28, 288), .85, axis=1)
    # Compare matched three-day windows a week apart.
    diff = free[-3:] - free.reshape(4, 7)[:, -3:]
    level = np.median(diff, axis=1)
    shift = level**3/(level**2+4**2)
    week = np.minimum(np.arange(len(y))[::-1] // (7*288), 3)
    return y + shift[3-week]


def model(y, H, start):
    z = adjust(y)
    q, w, holiday = profile(z, H, start)
    q = now(z, q, w)

    # Recent deviations from the typical profile can persist for hours.
    p, _, _ = profile(z[:-18], 18, start-dt.timedelta(minutes=90))
    error = (z[-18:]-p[4]).clip(-5, 5).mean()
    h = np.arange(1, H+1)
    q += .7*error*np.exp(-h/40)*(1-.85*np.exp(-h/5))
    q += .4*holiday*(q[8]-q)

    # Give the generic forecast more weight near the origin and when
    # the station's free-flow speed has changed substantially.
    weight = .15 + .2*np.exp(-h/100)
    if np.median(abs(z-y)) > 5:
        weight = np.maximum(weight, .6)
    return q, weight


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)[-8192:]
        good = np.isfinite(x)
        if len(x) < 28*288 + 30 or good.mean() < .9:
            return b
        if not good.all():
            x = np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])
        q, weight = model(x, H, start)
        out = weight*b + (1-weight)*q
        # Long constant readings often end at the 05:00 or 22:00 boundary.
        if good[-24:].all() and (x[-24:] == x[-1]).all():
            run = len(x) - np.flatnonzero(np.r_[True, x != x[-1]])[-1]
            clock = start.hour*12 + start.minute//5
            end = min((5*12-clock)%288, (22*12-clock)%288)
            h = np.arange(H)
            stay = (h < end)*np.exp(-h/(2*run))
            out += stay*(x[-1]-out)
        if np.isfinite(out).all():
            return np.sort(out.clip(min=0), axis=0)
    except Exception:
        pass
    return b
