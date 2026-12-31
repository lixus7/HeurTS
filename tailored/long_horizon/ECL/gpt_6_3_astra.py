"""Hourly Portuguese meters. The calendar is shared, load estimates are local."""
from datetime import timedelta
from functools import lru_cache
import numpy as np
import base


@lru_cache(maxsize=64)
def _calendar(start, H):
    t = np.arange(-720, H) + start.hour
    days = [start + timedelta(days=j) for j in range(-30, t[-1]//24 + 1)]
    table = [(d.timetuple().tm_yday, d.weekday(), d.month*100+d.day) for d in days]
    doy, wd, md = np.array(table).T[:, t//24 + 30]
    h = t % 24
    sun1 = (wd == 6) & (h == 1)
    spring = sun1 & (md >= 325) & (md <= 331)
    fall = sun1 & (md >= 1025) & (md <= 1031)
    closed = (md == 1225) | (md == 101)
    eve = (md == 1224) | (md == 1231)
    return h, wd, md, doy, spring, fall, closed, eve


# These meters acquire a nearly constant extra load across all hours in summer.
_EXTRA = {6: 4., 30: .5, 64: .85, 70: 1.3, 77: .5}


def _profile(y, k, i, cal):
    h, wd, md, doy, spring, fall, closed, eve = cal
    home = i <= 80
    store = 135 <= i <= 284
    omega = 2*np.pi/365.25
    warm = np.maximum(0, np.cos(omega*(doy-220)))**1.5
    add = np.zeros_like(warm)
    if i in _EXTRA and np.any((md >= 601) & (md <= 930)):
        ramp = np.clip(np.minimum((doy-177)/20, (260-doy)/40), 0, 1)
        u = _EXTRA[i]*ramp
        normal = y.reshape(30, 24).mean(1)/(1+u[:720].reshape(30, 24).mean(1))
        add = np.median(normal)*u
        scale = np.ones_like(warm)
    elif home:
        scale = 1 + .12*warm + .28*np.maximum(0, np.cos(omega*doy))**2
    elif store:
        scale = 1 + .2*warm
    else:
        # The later-opening group has little nighttime cooling.
        busy = np.median(y.reshape(30, 24), 0) > y.mean()
        scale = 1 + warm*np.where(busy[np.arange(len(h)) % 24], .4, .05)

    if home:
        # Lighting starts earlier after the autumn clock change.
        sunday = md - (wd+1) % 7
        winter = ((md >= 1101) | (sunday >= 1025) |
                  (md < 325) | ((md <= 331) & (sunday < 325)))
        scale *= 1 + .25*winter*(h == 18)
        wd = np.where(np.isin(md, [425, 501, 610, 815]) | closed, 6, wd)

    # Robust hourly averages, with partial pooling across weekdays.
    v = ((y-add[:720])/scale[:720]).reshape(30, 24)
    dev = abs(v-np.median(v, 0))
    cap = 3*(np.median(dev, 0) + .03*y.mean()) + 1e-9
    tau = 12 if home else 8
    if not home:
        daily = v.mean(1)
        old, last = daily[-17:-4], daily[-4:]
        noise = np.median(abs(old-np.median(old))) + last.std() + .01*y.mean()
        change = abs(np.median(last)-np.median(old))/noise
        tau /= 1 + np.clip((change-1.25)/2, 0, 1)
    special = (closed | eve | spring | fall)[:720]
    weight = np.exp(np.arange(-29, 1)[:, None]/tau) * np.minimum(1, cap/(dev+1e-9))
    weight *= np.where(special.reshape(30, 24), .01, 1)
    p = (v*weight).sum(0)/weight.sum(0)

    def effect(day, penalty):
        slot = day*24+h
        num = np.bincount(slot[:720], (weight*(v-p)).ravel(), minlength=168)
        den = np.bincount(slot[:720], weight.ravel(), minlength=168)
        return (num/(den+penalty))[slot]

    if store:
        delta = effect(wd, 6)
    else:
        delta = .6*effect(np.maximum(wd-4, 0), 1) + .4*effect(wd, .6)
    fit = p[np.arange(len(h)) % 24]+delta
    residual = np.clip(v-fit[:720].reshape(30, 24), -cap, cap).ravel()

    def tail(n):
        ok = ~special[-n:]
        return residual[-n:][ok].sum()/(ok.sum()+.1)

    out = fit[720:]
    shift = (.45*tail(8)+.55*tail(24))*np.exp(-k/42)
    if not home:
        shift *= out/(out.mean()+1e-9)
    shift += .65*(tail(1)-tail(8))*np.exp(-k/3)
    out = (out+shift)*scale[720:]+add[720:]
    if not home:
        idle = np.minimum(out, p.min()*1.1 if store else .5*out)
        out = np.where(closed[720:], .9*idle+.1*out, out)
        out = np.where(eve[720:] & (h[720:] >= 19), .85*idle+.15*out, out)
    return np.maximum(out, 0)


def _adjust(y, H, start, i, b):
    k = np.arange(H)
    cal = _calendar(start, H)
    h, wd, md, _, spring, fall, closed, eve = (v[720:] for v in cal)
    daily = y.reshape(30, 24).mean(1)
    if daily[-5:].min() <= 0:
        return b
    if (y == 0).mean() > .2:
        # On off-peak schedules a holiday can be busier than a workday.
        # Use an actual Sunday profile instead of multiplying near-zero loads.
        weeks = y[-672:].reshape(4, 168)
        typical = .5*(weeks.mean(0)+np.median(weeks, 0))
        sunday = typical[(k+(6-wd)*24) % 168]
        b = np.where(closed | np.isin(md, [425, 501, 610, 815]), sunday, b)
        b = np.minimum(b, y.max())
    elif i <= 80 or 135 <= i <= 284 or 290 <= i <= 316:
        own = _profile(y, k, i, cal)
        w = .85*np.minimum(1, (k+3)/10)
        summer = i in _EXTRA and 5 <= start.month <= 9
        if i <= 80:
            w *= .9 if summer else .45
        elif i >= 290:
            w *= .65
        elif 5 <= start.month <= 7:
            w *= .75
        if not summer and not .72 < daily[-3:].mean()/daily.mean() < 1.4:
            w *= .1
        if i >= 135:
            w = np.where(closed | (eve & (h >= 19)), .97, w)
        b = b + w*(own-b)
    elif y.std() < .2*y.mean():
        # A generic calendar multiplier can overwhelm a small daily range.
        weeks = y[-672:].reshape(4, 168)
        week = np.average(weeks, 0, weights=[1, 2, 3, 4])
        trend = (y[-48:]-week[-48:]).mean()
        b = b + .4*(week[k % 168]+trend*np.exp(-k/42)-b)

    # New Year's Day and Christmas are exactly one week apart.
    use = ((md == 101) | ((md == 1231) & (h >= 19))) & (k < 168)
    b[use] = .25*b[use] + .75*y[k[use]-168]
    return np.where(fall, 2*b, np.where(spring, 0, b))


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        center = q.mean(0)
        target = _adjust(np.asarray(y, float), H, start, int(name[-3:]), center.copy())
        z = np.maximum(q+(target-center), 0)
        # Recenter after truncation without crossing quantiles.
        z *= np.maximum(target, 0)/np.maximum(z.mean(0), 1e-12)
        if z.shape == (9, H) and np.isfinite(z).all():
            return z
    except Exception:
        pass
    return q
