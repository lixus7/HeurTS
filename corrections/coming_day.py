"""Calendar contrasts estimated on whole weeks, anchored by recent days.

For both calendar adjustments, x has shape (weeks, 7, slots per day).
The forecast starts at slot 0 of day 0. The preceding day is day 6.
Small denominators (1e-8 or 1e-9) are used only in dimensionless units.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d

TRANSFER = True
POOL = True
PULSE = True


def ramp(a):
    return np.clip(a, 0., 1.)


def block(z):
    """Search a two-day interval on the weekly circle; include slope cues."""
    m = z.shape[1]

    def contrast(a):
        # With seven centered days, the sum of a consecutive pair is
        # proportional to the difference of the two group means.
        energy = (a + np.roll(a, -1, axis=0))**2
        return (energy/(energy.mean()+1e-9)).ravel()

    # Equal energy for level and slope. Slide the cut through every slot.
    energy = contrast(z) + contrast(np.diff(z, axis=1, prepend=z[:, :1]))
    cs = np.cumsum(np.r_[0., energy, energy[:m-1]])
    start = np.argmax(cs[m:] - cs[:-m])
    return ((np.arange(7*m) - start) % (7*m)).reshape(7, m)//m


def pool(v, loo, p, day, clock, lead, bound):
    """Shrink the five mostly alike days together, test both days off separately."""
    n = len(v)
    phase = block(v.mean(0))
    # Re-estimate the boundary on each set of other weeks as well.
    match = np.array([block(z) for z in loo])

    def project(z, labels, separate=False):
        rest = labels < 2
        off = z if separate else (z*rest).sum(-2, keepdims=True)/2
        return np.where(rest, off, (z*~rest).sum(-2, keepdims=True)/5)

    def evidence(target, estimate, labels, folded):
        scale = abs(target).mean()
        if scale < 1.e-8:
            return 0., 0.

        def score(z):
            return 1-abs(target-z).mean()/scale

        single = score(estimate)
        joint = score(project(estimate, labels))
        split = score(project(estimate, labels, True))
        check = score(project(estimate, folded))
        # 5% to 25% improvement over ignoring weekdays. Re-estimating
        # the boundary from one week can be noisy, so allow +/-10%.
        # A 20-point loss to seven independent days vetoes pooling.
        trust = ramp((joint-.05)/.2)*ramp((check+.1)/.2)
        trust *= ramp(1.+5*(max(joint, split)-single))
        return trust, split-joint

    a, da = evidence(v, loo, phase, match)
    # Weather may hide stable clock-time changes under a shifting level.
    b, db = evidence(np.diff(v, axis=-1), np.diff(loo, axis=-1),
                     phase[:, 1:], match[:, :, 1:])
    trust = max(a, b)
    if not trust:
        return 0.
    # Split evenly on ties. An advantage of 1/12 gets the full share.
    alpha = ramp(.5+6*(a*da+b*db)/(a+b))
    template = v.mean(0)
    pattern = (1-alpha)*project(template, phase) + alpha*project(template, phase, True)

    # Preserve the forecast level at each clock position. With only
    # one observation of a slot, its centered contrast is exactly zero.
    def center(z):
        return z - (np.bincount(clock, z)/np.bincount(clock))[clock]

    target = center(pattern[day, clock])
    predicted = center(p)
    diff = target-predicted
    strength = np.mean(target**2)
    align = np.mean(target*predicted)/(strength+1e-8)
    # Fade from 85% to 110% of the historical amplitude to protect
    # already strong contrasts. Give the base forecast the first day
    # to phase in the shift and keep at least a fifth of its estimate.
    trust *= ramp((1.1-align)/.25)
    # Two weeks suffice for a first check. Quadruple the discount when
    # weeks double, since both estimation noise and its benefit decline.
    return .8*trust*(2/n)**2*ramp(lead)*np.clip(diff, -bound, bound)


def transfer(x, v, skill, p, day, clock, lead, bound):
    """Match each forecast time to recent observations of a similar day type."""
    n, _, m = x.shape
    # At least four weeks for three weekday samples and a held-out week.
    trust = ramp((skill-.05)/.2)*ramp((n-2)/2)
    if not trust:
        return 0.
    w = np.median(v, axis=0)

    def near(a):
        # Morning and evening can have different peers. Half a day
        # still includes enough of the neighboring rush-hour slots.
        return uniform_filter1d(a, m//2, axis=-1, mode='nearest')

    noise = near(abs(v-w).mean((0, 1)))
    # Include 1/4 of the global error to stabilize quiet hours.
    noise += .25*noise.mean() + 1e-8
    distance = near(abs(w[:, None]-w))/noise
    sim = np.exp(-distance**2)
    recent = x-w
    prev = sim[day, 6, clock]*(w[day, clock]+recent[-1, -1, clock]-p)
    # Look back one week with an e-folding time of one working week.
    # Require one effective peer for full strength. If all other days
    # are dissimilar, use the robust three-week same-day estimate.
    weights = sim*np.exp(np.arange(-6, 1)[None, :, None]/5.)
    mass = weights.sum(1)
    level = np.einsum("ijt,njt->nit", weights, recent)/(mass+1e-9)
    week = np.minimum(1., mass[day, clock])*(w[day, clock]+level[-1, day, clock]-p)
    alone = np.exp(1.-sim.sum(1))
    med = np.median(np.lib.stride_tricks.sliding_window_view(x, 3, axis=0), axis=-1)
    typical = med[-1, day, clock]-p
    # Prefer yesterday only when one-day residual changes are smaller
    # than seven-day changes, giving full weight at a one-third saving.
    step = abs(np.diff(recent.reshape(-1, m), axis=0)).mean()
    drift = abs(np.diff(x, axis=0)).mean()
    a = ramp(3-3*step/(drift+1e-8))

    # With weekday types fixed, replay the rolling level update.
    # Compare each clock region against last week and the three-week median.
    ref = (x[2:-1]+med[:-1])/2
    one = ref+sim[:, 6]*(w+recent[2:-1, -1:]-ref)
    many = ref+np.minimum(1., mass)*(w+level[2:-1]-ref)
    pred = a*one+(1-a)*(many+alone*(med[:-1]-many))
    err = near(abs(pred-x[3:]).mean(0))
    base_err = near(abs(ref-x[3:]).mean(0))
    # A tenth of the typical error stabilizes low-traffic hours.
    # A tie gives half credit, +/-1/6 changes that to all or none.
    gain = (base_err-err)/(base_err+.1*base_err.mean()+1e-8)
    trust *= ramp(.5+3*gain[day, clock])
    base = np.clip(week, -bound, bound)
    base += alone[day, clock]*(np.clip(typical, -bound, bound)-base)

    # Only a proxy forecast is available for replay. Limit to half
    # the adjustment and ramp up over the first half day.
    return .5*trust*ramp(2*lead)*(a*np.clip(prev, -bound, bound) + (1-a)*base)


def pulse(y, q, m):
    """Handle a short active interval with irregular amplitude and quiet nights."""
    # Two days show repetition. Four weeks limit bias from varying day length.
    x = y[-28*m:]
    if len(x) < 2*m or not np.isfinite(x).all():
        return
    lo = x.min()
    span = x.max()-lo
    if span <= 0 or not np.isfinite(span):
        return
    z = (x-lo)/span
    # Require 1/4 to 1/2 of values at the floor. Use a tenfold larger
    # threshold for activity to ignore tiny fluctuations at the edges.
    gate = ramp(((z<.001).mean()-.25)/.25)
    if not gate:
        return
    idx = np.arange(-len(x), 0)%m
    peak = np.zeros(m)
    np.maximum.at(peak, idx, z)
    active = peak > .01
    w = active.mean()
    # Focus on short days. Fade at 3-6 h (too few samples) and
    # 9.6-12 h (sustained activity becomes more likely).
    gate *= ramp((.5-w)/.1)*ramp((w-.125)/.125)
    if not gate:
        return
    ph = np.exp(2j*np.pi*np.arange(m)/m)
    # Circular concentration relative to one continuous interval.
    # Tolerate small gaps, reject fragmented activity below 70%.
    compact = abs(np.mean(active*ph))/(np.sin(np.pi*w)/np.pi)
    gate *= ramp((compact-.7)/.2)
    # Require 10-20% deviations from the hourly average, or 25-50%
    # relative daily variation, to leave stable clear periods alone.
    diff = abs(z-uniform_filter1d(z, max(m//24, 1))).mean()/z.mean()
    daily = z[-(len(x)//m)*m:].reshape(-1, m).mean(1)
    cv = daily.std()/(daily.mean()+1e-8)
    gate *= ramp(max((cv-.25)/.25, (diff-.1)/.1))
    if not gate:
        return
    # Equal slot weights avoid over-counting the last partial day.
    # For intermittent peaks use a conservative active-hour prior of
    # 20% of the observed peak. Correct 2/5 of the relative discrepancy,
    # cap both directions and phase in over six hours.
    duty = (np.bincount(idx, z)/np.bincount(idx)).mean()/w
    delta = np.clip(2*(.2-duty), -.3, .25)
    lead = np.arange(1, q.shape[1]+1)/m
    return lo+(q-lo)*(1+gate*ramp(4*lead)*delta)


def adjust(y, q, H, m, freq):
    """Apply at most one pulse rescaling or the two calendar offsets."""
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    if not np.isfinite(q).all():
        finite = y[np.isfinite(y)]
        fill = finite[-1] if len(finite) else 0.
        q = np.sort(np.where(np.isfinite(q), q, fill), axis=0)
    # At least six slots per half day for the local comparison.
    if m < 12 or not H or not str(freq).upper().endswith(('H', 'T', 'MIN')):
        return q
    if PULSE:
        with np.errstate(all='ignore'):
            alt = pulse(y, q, m)
            if alt is not None and np.isfinite(alt).all():
                return np.maximum(alt, 0.) if np.nanmin(y) >= 0 else alt
    n = len(y)//(7*m)
    if n < 2:
        return q
    x = y[-n*7*m:].reshape(n, 7, m)
    valid = np.isfinite(x)
    # Allow roughly two missing days per week. Prefer same-weekday
    # imputation, then same clock time, finally interpolate any gaps.
    if valid.mean() < .7:
        return q
    with np.errstate(all='ignore'):
        if not valid.all():
            x = np.where(valid, x, np.nan)
            fill = np.nanmedian(x, 0)
            fill = np.where(np.isfinite(fill), fill, np.nanmedian(x, (0, 1)))
            x = np.where(valid, x, fill)
            g = np.isfinite(x)
            if not g.all():
                x = np.interp(np.arange(x.size), np.flatnonzero(g), x[g]).reshape(x.shape)
        s = x.std()
        if not s or not np.isfinite(s):
            return q
        loc = x.mean()
        x = (x-loc)/s
        v = x-x.mean(1, keepdims=True)
        scale = abs(v).mean()
        if scale < 1.e-8:
            return q
        loo = (v.sum(0)-v)/(n-1)
        skill = 1-abs(v-loo).mean()/scale
        t = np.arange(H)
        # Each calendar adjustment is clipped before blending to half
        # the base 10%-90% width, protecting its high-confidence slots.
        args = (t//m%7, t%m, (t+1)/m, .5*(q[-1]-q[0])/s)
        shift = 0.
        if POOL:
            shift += pool(v, loo, (q.mean(0)-loc)/s, *args)
        if TRANSFER:
            shift += transfer(x, v, skill, (q[4]-loc)/s, *args)
        if not np.any(shift):
            return q
        out = q + shift*s
        if np.nanmin(y) >= 0:
            out = np.maximum(out, 0.)
        return out if np.isfinite(out).all() else q
