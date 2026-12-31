"""Quantile forecasts for ten-minute PV output in Alabama standard time."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
import base

Q = np.arange(1, 10) / 10
SLOT = np.arange(144)


def solar(day):
    """Approximate solar noon and half-width above 4 degrees, in 10 min slots."""
    w = 2*np.pi/365
    a = (day - 81)*w
    eq = 9.87*np.sin(2*a) - 7.53*np.cos(a) - 1.5*np.sin(a)
    noon = 72 - (4*(90 - 86.8) + eq)/10
    dec = -.409*np.cos(w*(day + 10 + 1.91*np.sin(w*(day - 2))))
    lat = np.deg2rad(32.8)
    cos_h = (np.sin(.07) - np.sin(lat)*np.sin(dec))/(np.cos(lat)*np.cos(dec))
    return noon, 72/np.pi*np.arccos(cos_h)


def weighted(x, weight):
    """Column quantiles by interpolating at the middle of each CDF step."""
    order = np.argsort(x, axis=0)
    v = np.take_along_axis(x, order, 0)
    w = np.take_along_axis(np.broadcast_to(weight, x.shape), order, 0)
    c = np.cumsum(w, axis=0) - w/2
    return np.array([np.interp(Q*b, a, y)
                     for a, b, y in zip(c.T, w.sum(0), v.T)]).T


def nowcast(out, past, today, clear, high, peak, morning):
    # Compare the last three hours with earlier trajectories in units of
    # clear-sky output. Use the original readings to retain fast fluctuations.
    r = len(today)
    floor = min(.05*peak, high[r-1])
    ratio = np.minimum(past/np.maximum(clear, floor), 1.25)
    current = np.minimum(today/np.maximum(high[:r], floor), 1.25)
    day, end = np.where((clear > floor) & (abs(SLOT-r) < 30))
    if not len(day):
        return
    lags = np.arange(min(r, 18))
    u = end[:, None] - lags
    w = np.minimum(high[r-1-lags], peak*.25)*np.exp(-lags/7)
    w = w*(clear[day[:, None], u] > floor)
    w /= w.sum(1, keepdims=True)
    e = ratio[day[:, None], u] - current[r-1-lags]
    dist = (((w*e).sum(1)/.1)**2 + (e[:, 0]/.1)**2
            + (e*e*w).sum(1)/.2**2 + ((end-r+1)/15)**2)
    a = np.argsort(dist)[:300]
    dist, day, end = dist[a], day[a], end[a]
    kernel = np.exp(-.5*dist/max(1, dist[min(30, len(a)-1)]/4))

    # Use only continuations still in daylight. Fade out the correction for
    # imperfect matches, then revert to the marginal curve near sunset.
    future = np.flatnonzero((SLOT >= r) & (SLOT < r+out.shape[1]) & (high > 0))
    h = future - r + 1
    v = np.minimum(end[:, None] + h, 143)
    w = kernel[:, None]*(clear[day[:, None], v] > floor)
    values = np.maximum(0, ratio[day[:, None], v] - e[a, :1]*np.exp(-h/2))
    target = weighted(values, w)*high[future]
    total = w.sum(0)
    mix = total/(total+3)*np.minimum(1, high[future]/(.12*peak))
    if morning:
        mix *= min(1, high[r-1]/(.08*peak))
    out[:, h-1] += mix*(target - out[:, h-1])


def forecast(y, H, start):
    r = start.hour*6 + start.minute//10
    n = (len(y)-r)//144
    if n < 14:
        raise ValueError("Insufficient daily history")
    history = y[-144*n-r:]
    past = history[:n*144]
    today = history[n*144:]
    days = start.timetuple().tm_yday + np.arange(-n, (r+H-1)//144+1)
    center, width = solar(days)

    # Warp complete days to today's solar clock. The site's response to
    # solar elevation and panel orientation is estimated from its own data.
    phase = (SLOT-center[n])/width[n]
    offset = 144*np.arange(n)[:, None]
    pos = center[:n, None] + phase*width[:n, None]
    x = np.interp(offset+pos, np.arange(n*144), past)
    clear = np.empty_like(x)
    for g in np.array_split(np.arange(n), max(1, n//18)):
        clear[g] = gaussian_filter1d(np.quantile(x[g], .9, axis=0), .8)
    peak = clear[-1].max()
    if peak <= 0:
        raise ValueError("No recent production")
    floor = peak*.05
    smooth = gaussian_filter1d(clear, 2)
    gain = (smooth[-1]+floor)/(smooth+floor)
    adj = x*np.clip(gain, .7, 1.4)
    trend = np.clip(gain[0]**.25, .95, 1.05)
    wt = np.exp(np.arange(-n, 0)/36)[:, None]
    q = gaussian_filter1d(weighted(adj, wt), .8)*trend
    high = q[-1]
    k = np.arange(H) + r
    i = n + k//144
    t = center[n] + width[n]*(k%144-center[i])/width[i]
    out = np.array([np.interp(t, SLOT, b) for b in q])

    # A cloudy afternoon carries some information across one night.
    morning = phase[r] < 0
    mask = (phase > .35) & (phase < .85)
    sel = i == n + int(not morning)
    if sel.any() and (morning or mask[:r].any()):
        levels = x[:, mask].sum(1)/np.maximum(clear[:, mask].sum(1), floor)
        if morning:
            level = levels[-1]
        else:
            mask &= SLOT < r
            level = today[mask[:r]].sum()/max(high[mask].sum(), floor)
        tilt = np.clip(level - levels.mean(), -.5, .3)*3
        weights = wt*np.exp(tilt*adj/np.maximum(high, floor))
        q1 = gaussian_filter1d(weighted(adj, weights), .8)*trend
        out[:, sel] = np.array([np.interp(t[sel], SLOT, b) for b in q1])

    if r and high[r-1] > .01*peak and high[r] > 0:
        aligned = center[n] + (SLOT-center[:n, None])*width[n]/width[:n, None]
        env = np.interp(offset+aligned, np.arange(n*144), clear.ravel())
        nowcast(out, past.reshape(n, 144), today, env, high, peak, morning)
    return out


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, float)[-8192:]
        valid = np.flatnonzero(np.isfinite(x))
        if not len(valid) or not np.any(x[valid] > 0):
            return np.zeros((9, H))
        unit = x[x > 0].min()
        if len(valid) < len(x):
            x = np.interp(np.arange(len(x)), valid, x[valid])
        p = forecast(x, H, start)
        if np.allclose(x[valid]/unit, np.rint(x[valid]/unit), atol=.001):
            p = np.rint(p/unit)*unit
        if p.shape == (9, H) and np.isfinite(p).all():
            return np.sort(np.maximum(p, 0), axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
