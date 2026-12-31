"""Adjust only when past profiles, week effects or annual drift warrant it.

Ramps interpolate across approximate signal bands. Intraday scales
are the observed range (LIGHT) or standard deviation (WEEK). The 1e-9
terms keep ratios defined for empty or exactly repeating phases.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

LIGHT = True
WEEK = True
DRIFT = True


def unit(x):
    return np.clip(x, 0., 1.)


def light(x, q, m, lead):
    # x ranges from 0 to 1. The minimum is an observed night value.
    # Need two days to check repetition. Fade in week two as the
    # baseline gets enough examples. Ignore 0.1% sensor-floor jitter.
    n = len(x)//m
    if n < 2 or n >= 14:
        return q
    days = x[-n*m:].reshape(n, m)
    dark = (days.max(0) < .001).mean()  # ~7 to 12 h always dark
    w = unit((dark-.3)/.2)*unit((14-n)/7)
    if not w:
        return q
    active = days > .001
    # For one solid active block, circular concentration .5 to .75
    # corresponds to ~14 to 10 h. Reject sparse flashes (<2.4 to 4.8 h).
    profile = active.mean(0)
    radius = abs(profile @ np.exp(2j*np.pi*np.arange(m)/m))/(profile.sum()+1e-9)
    w *= unit((radius-.5)/.25)*unit((profile.mean()-.1)/.1)
    if not w:
        return q

    # Smooth the mean over all observations, including the partial day.
    phase = np.arange(-len(x), 0) % m
    mu = np.bincount(phase, weights=x)/np.bincount(phase)
    mu = gaussian_filter1d(mu, m/36, mode='wrap')  # 40 min blurs local spikes
    h = np.arange(q.shape[1])
    # Ratio of root mean squares on the same phases of the forecast.
    curve = mu[h % m]
    old = q.mean(0)
    amplitude = np.sqrt((old@old+1e-9)/(curve@curve+1e-9))
    # Split energy-scale mismatch in log space, at most a doubling.
    # A broad uniform fan on [0, 2*target] expresses two-day uncertainty.
    # Phase replacement fades by four days (two independent pairs).
    tilt = curve*np.clip(np.sqrt(amplitude), .5, 2.)
    ref = np.arange(1, 10)[:, None]/5
    short = unit((4-n)/2)
    # Below 8 h of activity, trim up to a third for rare bright spells.
    tilt *= np.clip(3*profile.mean(), 2/3, 1.)
    target = q+short*(ref*tilt-q)

    # Total variation per unit output, normalized for diffusive steps.
    # At 3 to 4.5 times this scale, trim up to a third for flicker,
    # halved if the narrow-peak correction already applies. Carry half
    # of yesterday's anomaly (bounded by one mean) for a few days.
    rough = abs(np.diff(x)).sum()*np.sqrt(m)/x.sum()
    ratio = days[-1].mean()/days.mean()
    carry = np.clip(ratio-1, -1, 1)*np.exp(-lead/3)
    factor = 1 + (1-short)*carry/2 - (1-.5*short)*unit((rough-3)/1.5)/3
    # Leave 20-40% to the baseline, more with more data. Protect first 2 h.
    weight = w*(.6+.2*short)*(1-np.exp(-lead*12))
    alt = q + weight*(factor*target-q)

    # The latest hour can reveal the current day's brightness.
    # Require a similar shape. A tiny ridge and a 2% error floor protect
    # twilight. Allow heavy shade to 4x brightening, full trust above
    # 10% peak. Ramp for 30 min and decay on a 4 h weather timescale.
    k = max(1, m//24)
    last, template = x[-k:], mu[-k:]
    if last.max() > .001 and template.max() > .001:
        scale = np.clip((template@last+.001)/(template@template+.001), .1, 4.)
        miss = abs(last-scale*template).sum()/(last.sum()+.02*k)
        trust = w*unit(1-miss)*unit(template.max()/.1)
        now = trust*unit(lead*48)*np.exp(-lead*6)
        # Start one roughness unit below the flicker band.
        now *= unit(rough-2)
        alt += now*(ref*scale*curve-alt)
    return alt


def counts(X, x, q, m, lead):
    # Check for Poisson-like counts on a lattice of unknown offset.
    # Differences of .4 to .8 SD downweight smooth signals. Require
    # four values. The lower decile estimates a common grid while
    # tolerating fine glitches. Resolve >=1% SD, 98% within .001 step.
    n = len(X)
    step_sd = np.diff(x).std()
    trust = unit((step_sd-.4)/.4)
    if not trust:
        return q
    d = np.diff(np.unique(x))
    if len(d) < 3:
        return q
    grid = np.quantile(d, .1)
    if grid < .01 or (abs(x/grid-np.rint(x/grid)) < .001).mean() < .98:
        return q
    # Independent Poisson differences have variance twice the mean in
    # counts. Allow mild dependence (.8-2) and taper by a factor of two.
    disp = step_sd**2/(2*grid*x.mean())
    trust *= unit((disp-.4)/.4)*unit((4-disp)/2)
    if not trust:
        return q

    # Weekly time-of-day rates. At each fold predict the left-out week
    # using the others, with one hour smoothing within weekdays.
    shape = gaussian_filter1d(X, m/24, axis=-1, mode='wrap')
    base = X.mean((1, 2))
    cross = (shape.sum(0)-shape)/(n-1)
    flat = (base.sum()-base)/(n-1)
    skill = 1-np.mean((X-cross)**2)/(np.mean((X-flat[:, None, None])**2)+1e-9)
    # Saving a fifth of held-out error gives full trust throughout WEEK.
    trust *= unit(skill/.2)
    if not trust:
        return q
    # Split last week and fortnight. Limit rate change to half the
    # historical rate. Start near midweek, keep 1/4 baseline by day 7.
    level = (base[-1]+base[-2:].mean())/2
    scale = np.clip(level/base.mean(), .5, 1.5)
    target = np.resize(shape.mean(0), q.shape[1])*scale
    delta = target-q.mean(0)
    w = .75*trust*unit((lead-3)/4)
    return q+w*(np.maximum(0., q+delta)-q)


def level(X, x, q, m, lead):
    # Look past the first week only. Estimate the common level change
    # separately from the clock and weekday pattern.
    n = len(X)
    mean_day = X.mean(1)
    half = n//2
    a, b = mean_day[:half].mean(0), mean_day[half:].mean(0)
    repeat = np.sqrt(max(0., np.mean((a-a.mean())*(b-b.mean()))))
    # Repeated daily shape needs ~1/4 to 1/2 SD and smooth steps
    # (roughly complementary range). Avoid censored series with 1-5%
    # piled at their floor. Week-to-week changes should be widespread
    # (clock-wise CV .4-.8) and discernible (.1-.3 SD across weeks).
    strength = unit((repeat-.25)/.3)*unit((.75-np.diff(x).std())/.3)
    strength *= unit((.05-np.mean(x==0))/.04)
    if not strength:
        return q
    change = abs(np.diff(X, axis=0)).mean((0, 1))
    strength *= unit((.8-change.std()/(change.mean()+1e-9))/.4)
    strength *= unit((mean_day.std(0).mean()-.1)/.2)
    if not strength:
        return q

    # For an incomplete future week, fill its missing weekdays
    # from the preceding forecast week only for estimating the mean.
    width = 7*m
    p = q.mean(0)
    extra = -len(p) % width
    z = np.r_[p, p[-width:-width+extra]] if extra else p
    delta = np.repeat(X[-1].mean()-z.reshape(-1, width).mean(1), width)[:len(p)]
    # Ramp through week two. Retain 1/4 baseline, limit motion to one
    # forecast half-width to avoid tracking an exceptional week.
    w = .75*strength*unit(lead/7-1)
    bound = (q[-1]-q[0])/2
    return q + w*np.clip(delta, -bound, bound)


def pair(X, q, m, lead):
    # Time of week for a two-day low. A morning ramp that comes later
    # every weekend can be easier to spot than the dip in energy.
    n = len(X)
    Y = X-X.mean(1, keepdims=True)
    d = np.diff(Y.ravel())
    rho = (d[1:]@d[:-1])/(d@d+1e-9)
    # Weak to clear increment correlation (.2-.5) and a daily pattern
    # worth a quarter to half an SD. Use two-hour ramps to see openings.
    gate = unit((rho-.2)/.3)*unit((X.mean((0, 1)).std()-.25)/.25)
    if not gate:
        return q

    def sums(v, k):
        u = np.cumsum(np.r_[0., v.ravel(), v.ravel()[:k-1]])
        return u[k:]-u[:-k]

    flat = Y.reshape(n, -1)
    ramps = (flat-np.roll(flat, m//12, axis=1)).reshape(Y.shape)
    # For each possible start, compare the two days' summed changes
    # across distinct weeks. Exclude each week's own squared changes.
    z = ramps+np.roll(ramps, -1, axis=1)
    cross = (z.sum(0)**2-(z*z).sum(0))/(n*(n-1))
    noise = ramps.var((0, 1))  # 1/4 pooled variance regularizes quiet hours
    repeat = sums(cross/(noise+.25*noise.mean()+1e-9), m)/m
    depth = -sums(Y.mean(0), 2*m)/(2*m*(abs(Y).mean()+1e-9))
    start = np.argmax(repeat+depth)
    day = ((np.arange(7*m)-start) % (7*m)//m).reshape(7, m)
    off = day < 2

    def fit(z, split):
        low = (z*off).sum(-2, keepdims=True)/2
        return np.where(off, low+split*(z-low), -.4*low)  # -2/5 balances the week

    def check(z):
        alt = fit((z.sum(0)-z)/(n-1), 0.)
        return 1-abs(z-alt).mean()/(abs(z).mean()+1e-9)

    # Full credit at half a typical deviation and 20% leave-out gain
    # conditional on the selected pair. This is a consistency check only.
    gate *= unit(2*depth[start])*unit(max(check(Y), check(ramps))*5)
    if not gate:
        return q
    # Allow the two days to differ but shrink this difference by half.
    yhat = fit(Y.mean(0), .5)
    p = q.mean(0)
    j = np.arange(len(p)) % m
    clock = np.bincount(j, p)/np.bincount(j)
    target = clock[j]+np.resize(yhat, len(p))
    spread = q[-1]-q[0]
    # Protect narrow intervals (.3-.7 SD) and horizons without a full
    # week (2-7 days). Ramp over day one. Retain at least 1/4 baseline,
    # reduce as more week pairs inform it. Cap by one interval width.
    gate *= unit((spread.mean()-.3)/.4)*unit((lead[-1]-2)/5)
    w = .75*gate*(2/n)*unit(lead)
    return q+w*np.clip(target-p, -spread, spread)


def drift(y, q, m, H):
    # A small amount of annual growth for *positive* series.
    # Shrink towards flat if last year's scale is unstable, declines
    # dominate annual comparisons, or the forecast already moves a lot.
    # A dozen years covers several cycles without pooling distant eras.
    n = min(12, len(y)//m)
    if n < 2 or np.any(y < 0):
        return q
    X = y[-n*m:].reshape(n, m)
    if not np.isfinite(X).all() or X[-1].min() <= 0:
        return q
    level = X[-1].mean()
    # Taper when fewer than half rise, stop below a quarter. A last-year
    # CV of 50% or a forecast shift of 10% swamps a small drift.
    up = (X[1:] > X[:-1]).mean()
    w = unit(4*up-1)*unit(1-2*X[-1].std()/level)
    w *= unit(1-abs(q[4, :m].mean()/level-1)/.1)
    if w <= 0:
        return q
    # Mean of visible history median seasonal changes / previous annual
    # mean was 4.3%. Cap at 15% of central 80% width (~.38 Gaussian SD).
    trend = .04*level*np.arange(1, H+1)/m
    return q+w*np.minimum(trend, .15*(q[-1]-q[0]))


def adjust(y, q, H, m, freq):
    """Return ordered deciles, leaving the inputs untouched."""
    if not np.isfinite(q).all():
        observed = y[np.isfinite(y)]
        fill = observed[-1] if len(observed) else 0.
        q = np.sort(np.where(np.isfinite(q), q, fill), axis=0)
    if not H:
        return q
    with np.errstate(all='ignore'):
        if DRIFT and freq in ('M', 'Q') and m > 1:
            p = drift(y, q, m, H)
        elif m >= 12 and freq.endswith(('T', 'H', 'min')) and len(y) >= 2*m:
            p = intraday(y, q, H, m)
        else:
            return q
    if p is q or not np.isfinite(p).all():
        return q
    # Check the entire original history before using a physical zero.
    if not (y < 0).any():
        p = np.maximum(p, np.minimum(q, 0.))
    return np.maximum.accumulate(p, axis=0)


def intraday(y, q, H, m):
    # Require resolution for two-hour ramps. Limit to eight recent weeks
    # and at most 10% interpolation so invented shape cannot dominate.
    y = y[-56*m:]
    ok = np.isfinite(y)
    if ok.mean() < .9:
        return q
    if not ok.all():
        t = np.arange(len(y))
        y = np.interp(t, t[ok], y[ok])
    lo = y.min()
    scale = y.max()-lo
    if not np.isfinite(scale) or scale <= 0:
        return q
    lead = (np.arange(H)+1)/m
    p = q
    x = (y-lo)/scale
    if LIGHT and (x < .001).mean() > .25:  # cheap six-hour night screen
        u = (q-lo)/scale
        v = light(x, u, m, lead)
        if v is not u:
            p = lo+scale*v
    n = len(x)//(7*m)
    # Two weeks suffice for contrasts, three for holding out a week
    # with two left to estimate rates or a drifting level.
    if WEEK and n >= 2 and H > 2*m:
        x = x[-n*7*m:]
        std = x.std()
        if std > 0:
            x = x/std
            X = x.reshape(n, 7, m)
            scale = scale*std
            u = (p-lo)/scale
            v = u
            if n >= 3:
                v = counts(X, x, u, m, lead)
                if v is u and H > 7*m:
                    v = level(X, x, u, m, lead)
            v = pair(X, v, m, lead)
            if v is not u:
                p = lo+scale*v
    return p

