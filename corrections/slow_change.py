"""Evidence-gated postprocessing of nine marginal deciles."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

SOLAR = True
LEVEL = True
TREND = True
SKEW = True
PROBS = np.arange(1, 10) / 10
# Tiny denominator terms below prevent division by zero on nearly flat data.


def ramp(x):
    return np.clip(x, 0., 1.)


def _deciles(x):
    """Columnwise interpolated order statistics, ignoring missing days."""
    z = np.sort(x, axis=0)
    j = np.arange(z.shape[1])
    rank = PROBS[:, None] * np.maximum(0, np.isfinite(z).sum(0) - 1)
    k = rank.astype(int)
    low = z[k, j]
    high = z[np.ceil(rank).astype(int), j]
    return np.nan_to_num(low + (rank-k) * (high-low))


def _daylight(duration):
    """Robust line through hours of activity, in fractions of a day."""
    n = len(duration)
    length = np.median(duration)
    if n < 14:
        return length, 0.
    # Withhold one day at a time. Does linear extrapolation beat a flat mean?
    i = np.arange(n//2, n)
    sx = duration.cumsum()[i-1]
    st = (np.arange(n)*duration).cumsum()[i-1]
    slope = 12 * (st - (i-1)*sx/2) / (i**3-i)
    miss = duration[i] - sx/i
    gain = 1 - np.sum(abs(miss-slope*(i+1)/2)) / (np.sum(abs(miss))+1e-12)
    if gain <= 0:
        return length, 0.
    t = np.arange(n) - (n-1)/2
    b = 0.
    # Three refits let the outliers lose influence. Half weight at two
    # median deviations, with 1% of a day as a timing tolerance.
    for _ in range(3):
        err = duration - length - t*b
        weight = 1 / (1 + (err / (2*(np.median(abs(err))+.01)))**2)
        tc = t - np.average(t, weights=weight)
        b = np.sum(tc*weight*duration) / (np.sum(tc**2*weight)+1)  # unit ridge
        length = np.average(duration-b*t, weights=weight)
    return length, np.clip(b, -.004, .004) * ramp(4*gain) * ramp((n-7)/14)


def _solar(y, q, m):
    n = min(len(y)//m, 56)
    if n < 2:
        return q
    y = y[-(n+1)*m:]
    lo = np.nanmin(y)
    scale = np.nanmax(y) - lo
    # Missing readings count as inactive, so reject more than 10% holes.
    if not scale > 0 or np.isfinite(y).mean() < .9:
        return q
    x = (y-lo)/scale
    days = x[-n*m:].reshape(n, m)
    # Darkness must recur at the same phases even on the brightest days.
    dark = ramp((np.mean(np.nanmax(days, 0) < .005)-.15)/.2)
    if dark <= 0:
        return q
    profile = np.nan_to_num(np.nanmean(days, 0))
    active = days > .01
    j = np.arange(m)
    angle = 2*np.pi/m
    # Locate noon mainly by occupancy. A quarter vote from intensity
    # resolves ties without chasing one unusually bright morning.
    center = np.angle((active.mean(0)+profile/4) @ np.exp(1j*angle*j))/angle
    dist = (j-center+m/2) % m - m/2
    similarity = np.corrcoef(profile, np.maximum(0, np.cos(angle*dist)))[0, 1]
    confidence = ramp((similarity-.55)/.25)*dark
    length, slope = _daylight(active.mean(1))
    if not confidence > 0 or length < .15:
        return q

    # Keep partial observations from the oldest day when data is scarce.
    rows = np.full(((len(x)+m-1)//m, m), np.nan)
    rows.ravel()[-len(x):] = x
    # Ignore slivers (< one tenth of a day), date each row at its midpoint.
    rows = rows[np.isfinite(rows).mean(1) > .1][-28:]
    age = np.arange(len(rows), 0, -1) - .5
    h = np.arange(q.shape[1])
    lead = (h+1)/m

    def aligned(ahead):
        ratio = np.clip(1 - slope*(age+ahead)/length, .7, 1.4)
        warped = [np.interp(center+dist*r, j, row, period=m)/r**1.5
                  for row, r in zip(rows, ratio)]
        # A half-bin minimum keeps the smoothing effective on coarse grids.
        return gaussian_filter1d(_deciles(warped), max(.5, m/64),
                                 axis=1, mode='wrap')[:, h % m]

    target = aligned(0)
    if slope:
        target += ramp(lead/10)*(aligned(10)-target)
    # Repeated peaks within 2% of the record on one day in four suggest
    # saturation. Do not extrapolate above the observed ceiling then.
    if np.mean(np.nanmax(days, 1) > .98) > .25:
        target = np.minimum(target, 1.)
    # Few days: a smooth daylight envelope with unknown cloud transmission.
    bell = np.cos(np.pi*np.clip(dist/(m*length), -.5, .5))**1.5
    prior = PROBS[:, None]*bell[h % m]
    short = (2/n)**2
    target += short*(prior-target)
    weight = confidence*(1-np.exp(-6*lead))*(.5*ramp((n-7)/7)+.85*short)
    return q + weight*(lo+scale*target-q)


def _level(y, q, m):
    """Shrink an uncertain far-ahead distribution if recent anomalies fade."""
    n = min(len(y)//m, 56)
    if n < 4:
        return q
    x = y[-n*m:].reshape(n, m)
    # Mean filling dilutes variance, so tolerate only 5% missing here.
    if np.isfinite(x).mean() < .95:
        return q
    x = np.where(np.isfinite(x), x, np.nanmean(x))
    s = x.std()
    if not s > 0:
        return q
    a = x.mean(0)
    r = x-a
    # Fitting each phase mean costs one degree of freedom. It also induces
    # negative correlation between distinct rows under the null.
    strength = 1 - r.var()/s**2*n/(n-1)
    weight = ramp((.6-strength)/.4)*ramp((.6-q[4].std()/s)/.3)
    weight *= ramp(((q[-1]-q[0]).mean()/s-.75)/.75)
    if n > 7:
        week = np.mean(r[7:]*r[:-7])/s**2 + 1/(n-1)
        weight *= ramp((.35-week)/.25)
    if not weight > 0:
        return q
    # At each origin use only the rows available at that point.
    j = np.arange(n//2, n)
    origin = j-min(3, n//2)
    ref = x.cumsum(0)[origin]/(origin+1)[:, None]
    local = x[origin]-ref
    beta = np.sum((x[j]-ref)*local)/(np.sum(local**2)+1e-14*s*s)
    weight *= ramp((.5-beta)/.4)
    if not weight > 0:
        return q
    # Remove the repeatable part of the day before pooling residual deciles.
    mu = x.mean()+ramp(strength*s*s/(a.var()+1e-10*s*s))*(a-x.mean())
    h = np.arange(1, q.shape[1]+1)
    target = mu[(h-1) % m]+np.quantile(x-mu, PROBS)[:, None]
    w = .85*weight*ramp((h/m-.25)/2)*ramp(6*h/len(y))*ramp(2*len(h)/len(y))
    return q + w*(target-q)


def _trend(y, q, p):
    n = min(len(y)//p, 64)
    if n < 8:
        return q
    x = y[-n*p:].reshape(n, p)
    # A few holes are tolerable when averaging, but not whole missing rows.
    if np.isfinite(x).mean() < .9:
        return q
    v = np.nanmean(x, axis=1)
    if not np.isfinite(v).all() or np.ptp(v) == 0:
        return q
    dv = np.diff(v)
    # One-step rolling tests of damped median slope vs the last level.
    slopes = np.median(np.lib.stride_tricks.sliding_window_view(dv, 3), axis=1)
    err = dv[3:]
    if not np.any(err):
        return q
    gain = 1 - np.sum(abs(err-.75*slopes[:-1]))/np.sum(abs(err))
    s = np.mean(abs(dv))
    b = np.clip(slopes[-1], -2*s, 2*s)
    w = ramp(2*gain)*ramp((n-7)/8)*ramp(dv[-1]*np.sign(b)/s)
    if not w > 0:
        return q
    # Only fill the part of the slope missing from the supplied forecast.
    j = np.arange(q.shape[1])
    t = j//p+1
    existing = np.nanmean((q[4]-x[-1, j % p])/t)
    d = np.sign(b)*max(0., .75*abs(b)-np.sign(b)*existing)
    if not d:
        return q
    limit = (q[-1]-q[0])/4
    return q+.5*w*np.clip(d*t/(1+(t-1)/4), -limit, limit)


def _skew(y, q, p):
    n = min(len(y)//p, max(24, 128//p))
    if n < 8 or n*p < 32:
        return q
    x = y[-n*p:].reshape(n, p)
    # Medians tolerate more gaps (15%); still require all phases for fitting.
    if np.isfinite(x).mean() < .85:
        return q
    mid = n//2
    phase = np.nanmedian(x[:mid], 0)
    if not np.isfinite(phase).all():
        return q
    r = x-phase
    # Require a repeatable absolute-error advantage in four later blocks.
    size = n//8
    gains = []
    for i in range(n-4*size, n, size):
        test = r[i:i+size]
        a = np.nanmean(abs(test-np.nanmedian(r[:i])))
        b = np.nanmean(abs(test-np.nanmean(r[:i])))
        gains.append((b-a)/(b+a+1e-12))
    w = ramp(10*(np.mean(gains)-np.std(gains)/2))
    shift = abs(np.nanmedian(r[:mid])-np.nanmedian(r[mid:]))
    w *= ramp(1-shift/(np.nanmean(abs(r-np.nanmedian(r)))+1e-12))
    if not w > 0:
        return q
    phase = np.nanmedian(x, 0)
    r = x-phase
    bias = np.nanmedian(r)-np.nanmean(r)
    gap = np.nanmedian(r)-np.mean(q[4]-phase[np.arange(q.shape[1]) % p])
    bound = np.minimum(abs(bias), (q[-1]-q[0])/4)
    d = np.sign(bias)*np.clip(gap*np.sign(bias), 0, bound)
    if not np.any(d):
        return q
    return np.sort(q+.6*w*d*(1-abs(np.arange(-4, 5)[:, None])/4), axis=0)


def adjust(y, q, H, m, freq):
    good = np.isfinite(y)
    if not np.isfinite(q).all():
        fill = y[np.flatnonzero(good)[-1]] if good.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, fill), axis=0)
    if not H or good.sum() < 8:
        return q
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    step = int(f[:len(f)-len(unit)] or '1')
    p = {'D': 7, 'B': 5}.get(unit, max(1, int(m)))
    day = {'S': 86400, 'SEC': 86400, 'T': 1440, 'MIN': 1440, 'H': 24}
    intraday = unit in day
    if intraday and (p < 12 or p*step != day[unit]):
        return q
    y = np.where(good, y, np.nan)
    with np.errstate(all='ignore'):
        lo, hi = np.nanmin(y), np.nanmax(y)
        if not lo < hi or not np.isfinite(hi-lo):
            return q
        a = _solar(y, q, p) if SOLAR and intraday else q
        if a is q and LEVEL and intraday:
            a = _level(y, q, p)
        if a is q and TREND:
            a = _trend(y, q, p)
        if a is q and SKEW and not intraday:
            a = _skew(y, q, p)
        if a is q or not np.isfinite(a).all():
            return q
        # Match the base forecast's ten-hit evidence for a hard bound.
        if np.sum(y == lo) >= 10:
            a = np.maximum(a, lo)
        elif lo >= 0:
            a = np.maximum(a, 0.)
        if np.sum(y == hi) >= 10:
            a = np.minimum(a, hi)
        return a
