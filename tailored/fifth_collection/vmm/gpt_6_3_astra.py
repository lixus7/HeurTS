"""VMM quarter-hourly stage forecasts, in metres and UTC."""
import numpy as np
import base

D = 96
P = np.arange(1, 10) / 10
Z = np.array([-1.282, -.842, -.524, -.253, 0, .253, .524, .842, 1.282])[:, None]

# Approximate e-folding times (hours) estimated from the falling limbs.
TAU = {
    'L01_495': 10, 'L04_00C': 6, 'L04_038': 10, 'L06_342': 11,
    'L08_093': 27, 'L08_115': 18, 'L08_202': 5, 'L09_154': 17,
    'L09_163': 20, 'L11_025': 18, 'L11_569': 8,
}


def _wednesday(x, start, H):
    # Kleine Gete has a short drawdown followed by an overshoot on Wednesdays.
    days = x.reshape(-1, D)
    w = (start.weekday() + np.arange(-len(days), 0)) % 7
    profiles = []
    for day in days[w == 2][-6:]:
        ref = np.linspace(np.median(day[20:28]), np.median(day[80:88]), D)
        profiles.append((day-ref)[28:80])
    effect = np.zeros(H)
    if profiles:
        p = np.median(profiles, axis=0)
        if p.min() < 0 and p.max() > 0:
            days[w == 2, 28:80] -= p
            j = np.arange(H)
            mask = ((j//D + start.weekday()) % 7 == 2) & (j%D >= 28) & (j%D < 80)
            effect[mask] = p[j[mask]%D-28]
    return effect


def _diurnal(x, h):
    # Get the typical UTC profile on days without a large runoff pulse.
    days = x[-(len(x)//D)*D:].reshape(-1, D)
    ranges = np.ptp(days, axis=1)
    days = days[ranges <= np.quantile(ranges, .65)]
    dev = days - np.median(days, axis=1)[:, None]
    profile = np.median(dev, axis=0)
    profile = np.convolve(np.pad(profile, 3, mode='wrap'), np.ones(7)/7, mode='valid')
    profile = .8*(profile-np.mean(profile))
    return profile[np.arange(-len(x), 0)%D], profile[(np.rint(h*4).astype(int)-1)%D]


def _stream(x, h, name):
    tau = TAU[name]
    daily = 0
    if name in ('L01_495', 'L04_038', 'L06_342', 'L08_115', 'L09_154', 'L11_025'):
        back, daily = _diurnal(x, h)
        x = x-back
    recent = x[-7*D:]
    long = np.quantile(x, P)
    short = np.quantile(recent, P)
    # Background stage moves more slowly than runoff.
    noisy = name in ('L08_202', 'L11_569')
    last = np.median(x[-3:]) if noisy else .7*x[-1] + .3*np.median(x[-3:])
    spread = max(long[5]-long[1], np.median(abs(x[D:]-x[:-D])), .002)
    normal = .3*long[4] + .45*short[4] + .25*short[2]
    local = .5*np.median(x[-24:]) + .5*np.quantile(x[-2*D:], .25)
    normal += .65*np.clip(local-normal, -2*spread, .85*spread)
    normal = min(normal, last+.5*spread)
    normal += .15*spread

    # Limit the dry-side spread and keep the empirical right tail for new rain.
    shape = .80*(long-long[4]) + .20*(short-short[4])
    shape[:4] = np.maximum(shape[:4], Z[:4, 0]*spread)
    shape[5:] = .6*shape[5:] + .4*(np.quantile(x, P[5:]+.04)-long[4])

    # A rising limb carries forward briefly. Allow a range of recession speeds.
    slope = .5*(last - np.median(x[-11:-8]))
    excess = max(last-normal, 0.)
    if name == 'L01_495':
        # Rapid, isolated releases have much shorter falling limbs.
        slope = last - np.median(x[-6:-3])
        sustained = np.clip((np.median(x[-D:])-normal)/max(excess, spread), 0, 1)
        tau *= .55 + .85*sustained
    rise = np.clip(slope*tau, -1.5*excess-spread, 2*excess+spread)
    if tau >= 15 and name != 'L09_163':
        # Propagation delay between sustained rainfall and a downstream crest.
        rising = min(last-x[-5], slope, (last-x[-13])/3)
        add = np.clip(rising*tau, 0, 2*excess)
        rise = rise + (.7+.5*Z)*add*np.clip(excess/spread, 0, 1)
    # Two recession components with a smaller, slower contribution from storage.
    age = h/tau
    rate = np.exp(.45*Z*np.minimum(1, excess/spread))
    u = age/rate
    keep = .9*np.exp(-u) + .1*np.exp(-u/4)
    stage = normal + (last-normal)*keep + (rise+excess)*u*np.exp(-1.8*u)
    width = np.sqrt(1-np.exp(-h/12))
    return stage + shape[:, None]*width + daily


def _gate_cycle(x, t, center, scale):
    # In active discharge periods two-hour changes recur about a lunar day apart.
    period = 99
    change = x[8:] - x[:-8]
    a = change[-2*D:]
    b = change[-2*D-period:-period]
    agreement = 2*(a@b)/(a@a+b@b+1e-12)
    weight = np.clip((agreement-.45)/.5, 0, 1)
    if weight == 0:
        return center
    delta = x[-1]-x[-period-1]
    profile = x[-period:] + delta*np.arange(period-1, -1, -1)/period
    mean = np.mean(profile)
    k = (np.rint(t*D).astype(int)-1)%period
    cycle = mean + (profile[k]-mean)*np.exp(-t/2)
    cycle += np.clip(delta, -scale, scale)*(1-np.exp(-t))
    return center + weight*(cycle-center)


def _slow(x, h, name):
    t = h/24
    now = x[-1]
    dy = x[D:] - x[:-D]
    scale = max(.001, np.median(abs(dy)), np.mean(abs(dy)))
    d6, d24, d48 = [now-np.median(x[-k-4:-k+4]) for k in (24, D, 2*D)]
    prev = np.median(x[-7*D:-2*D])
    relax = 1-np.exp(-np.maximum(t-1, 0)/2.5)
    if name == 'L10_058':
        # A slow flood wave may take another day to crest.
        trend = np.clip(4*d6, -2.5*scale, 2.5*scale)
        center = now + trend*t*np.exp(-t/1.6)
        center -= .65*max(0, now-prev)*relax
        sigma = .8*scale*t**.68 + relax*.25*abs(now-prev)
        return center + Z*sigma

    trend = np.clip(.4*(4*d6) + .4*d24 + .2*d48/2, -scale, scale)
    # A sudden large rise is less persistent than the ordinary drift.
    amp = max(.002, np.quantile(abs(dy), .90))
    strength = np.clip((max(d24, d48*.7)/amp-1)*1.5, 0, 1)
    jump = max(0., now-prev)*strength
    drift = 2*(1-np.exp(-t/2))*trend
    center = now + drift*(1-relax*strength) - relax*jump
    sigma = scale*t**.72 + relax*.55*jump
    if name == 'L03_438':
        # A controlled release may still be in progress even after the peak.
        peak = np.max(x[-2*D:])
        fall = np.clip((peak-now)/amp-1, 0, 1)
        center -= (1-strength)*fall*max(now-prev, 0)*(1-np.exp(-t/1.5))
        center = _gate_cycle(x, t, center, scale)
        sigma += .5*amp*np.sqrt(t)
    return center + Z*sigma


def _canal(x, h):
    # Noordede repeatedly refills after sharp drawdowns.
    level = .65*np.quantile(x[-3*D:], P) + .35*np.quantile(x[-10*D:], P)
    now = x[-1]
    drop = max(level[4]-now, 0)
    level -= .3*drop
    q = level[:, None] + (now-level[:, None])*np.exp(-h/8)
    recovery = min(4*max(now-x[-5], 0), max(level[0]-now, 0))
    return q + recovery*(h/4)*np.exp(-h/10)


def _forecast(y, H, start, name):
    n = min(42, len(y)//D)*D
    y = y[-n:]
    g = np.flatnonzero(np.isfinite(y))
    if len(g) < 5*D:
        raise ValueError('insufficient history')
    if np.ptp(y[g]) == 0:
        return np.full((9, H), y[g[-1]])
    x = np.interp(np.arange(n), g, y[g])
    # Count the trailing outage as additional lead time from the last reading.
    gap = n-1-g[-1]
    h = (np.arange(1, H+1)+gap)/4
    effect = _wednesday(x, start, H) if name == 'L09_154' else 0.
    x = x[:n-gap]
    if name in ('L03_438', 'L10_079', 'L10_058'):
        q = _slow(x, h, name)
    elif name == 'L02_42B':
        q = _canal(x, h)
    else:
        q = _stream(x, h, name)
    return np.sort(q + effect, axis=0)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
