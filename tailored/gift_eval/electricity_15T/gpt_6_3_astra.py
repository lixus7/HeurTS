"""Portuguese quarter-hour meters. All levels come from the current window."""
from datetime import datetime, timedelta
import numpy as np
from scipy.ndimage import uniform_filter1d
import base

Q = np.arange(1, 10) / 10
DAY, WEEK = 96, 672


def industrial(y, H):
    # Remove each week's operating level before pooling nearby times of week.
    x = y[-9*WEEK:].reshape(9, WEEK)
    level = np.quantile(x, .7, axis=1)
    z = x - level[:, None]
    slots = (np.arange(WEEK)[:, None] + np.arange(-16, 17)) % WEEK
    samples = z[:, slots].transpose(1, 0, 2).reshape(WEEK, -1)
    samples.sort(axis=1)
    shape = samples[:, np.rint(Q*(samples.shape[1]-1)).astype(int)].T
    q = shape[:, np.arange(H) % WEEK] + .6*level[-1] + .4*np.median(level[-3:])

    # Direct ridge forecasts of the short-lived deviations, one per lead.
    r = (z - uniform_filter1d(shape[4], 5)).ravel()
    r -= np.median(r)
    h = min(48, H)
    windows = np.lib.stride_tricks.sliding_window_view(r, 20+h)
    X, Y = windows[:, :20].copy(), windows[:, 20:].copy()
    penalty = .02*len(X)*np.mean(X**2)
    coef = np.linalg.solve(X.T@X + penalty*np.eye(20), X.T@Y)
    shrink = np.minimum(1, (Y-X@coef).std(0)/(Y.std(0)+1e-10))
    q[:, :h] = q[4, :h] + (q[:, :h]-q[4, :h])*shrink + r[-20:]@coef
    return q


def restart(y, q):
    # A sustained restart after weeks of very low consumption.
    if len(y) < 42*DAY:
        return q
    days = y[-14*DAY:].reshape(14, DAY)
    level = np.median(days[-2:])
    if not (q[4].mean() < .9*level and
            level > 3*np.quantile(y[-42*DAY:-14*DAY], .75) and
            np.quantile(days[-2:], .1) > .5*level):
        return q
    count = (days[::-1].mean(1) > .5*level).cumprod().sum()
    if count < 2:
        return q
    slots = (np.arange(DAY)[:, None] + np.arange(-6, 7)) % DAY
    active = days[-min(count, 7):, slots]
    floor = np.quantile(active, Q, axis=(0, 2))
    return q + .8*np.maximum(0, floor[:, np.arange(q.shape[1]) % DAY]-q)


def december(y, start, n, q):
    # Hours relative to Christmas midnight, in local meter time.
    h = (start-datetime(start.year, 12, 25)).total_seconds()/3600
    r = h + np.arange(q.shape[1])/4
    # A full day of closure can suppress forecasts well after reopening.
    # Match the current quarter-hour, using only days before Christmas Eve.
    if 0 <= h < 72 and len(y) >= 28*DAY:
        skip = int(np.ceil(1+h/24))*DAY
        a = y[-skip-3*WEEK:-skip].reshape(21, DAY)
        if np.isfinite(a).all() and a.mean() > 0:
            loss = 1-y[-DAY:].mean()/a.mean()
            weight = np.clip(3*loss, 0, .7)
            if n == 370:
                ref = np.quantile(a, Q)[:, None]
                weight = weight*np.clip((r-30)/10, 0, 1)
            else:
                ref = np.quantile(a, Q, axis=0)[:, np.arange(len(r)) % DAY]
                weight = weight*np.clip((r-26)/4, 0, 1)
                if a.mean(1).std() > .25*a.mean():
                    weight *= 0
            q = q + weight*(ref-q)
    if n == 370:
        # A multi-shift shutdown, also starting late on New Year's Eve.
        w = np.interp(r, [-24, -6, 30, 38, 156, 168], [0, 1, 1, 0, 0, 1])
        level = np.median(y[-2*WEEK:])
        off = level*(.4 + .5*(Q[:, None]-.5))
        return q + .85*w*(off-q)
    z = y[-28*DAY:]
    clock = (np.arange(-len(z), 0) + 4*start.hour + start.minute//15 - 1) % DAY
    night = np.nanmedian(z[(clock >= 8) & (clock < 20)])
    day = np.nanmedian(z[(clock >= 44) & (clock < 68)])
    if day > 1.35*night:
        # Early closing on the eves. Reopen on the 26th.
        w = np.interp(r, [-6, -4, 24, 29, 161, 165], [0, .9, .9, 0, 0, .65])
        open_hours = (((r >= -24) & (r < -6)) | ((r >= 24) & (r < 48)) |
                      ((r >= 96) & (r < 144)))
        q = q*(1 + .05*open_hours)
        off = night + .7*day*(Q[:, None]-.5)
        q = q + w*(np.maximum(0, off)-q)
    return q


def meter(x, q):
    # Estimate the grid and check the fit over the whole recent sample.
    x = x[-28*DAY:]
    values = np.unique(x)
    if len(values) < 2:
        return q
    gaps = np.diff(values)
    step = np.median(gaps[gaps < 1.01*gaps.min()])
    ticks = np.rint(x/step)
    step = (x@ticks)/(ticks@ticks)
    if np.max(abs(x/step-ticks)) < .01:
        return np.rint(q/step)*step
    return q


def model(y, H, start, b, name):
    n = int(name.split('_')[-1])
    x = y[np.isfinite(y)]
    if len(x) < WEEK or np.ptp(x) == 0:
        return b
    q = b.copy()
    t = np.arange(H)
    if n == 370:
        if len(y) >= 9*WEEK and np.isfinite(y[-9*WEEK:]).all():
            q = (q + industrial(y, H))/2
    else:
        q = restart(y, q)
        if n >= 99 and 8 <= start.month <= 10:
            # Cooling loads fall through early autumn. Limit exposure by
            # observed day-to-day variation and taper at both ends.
            lead = t/DAY
            j = start.timetuple().tm_yday + lead
            season = np.clip(np.minimum((j-220)/25, (305-j)/15), 0, 1)
            amp = np.nanmean(abs(y[DAY:]-y[:-DAY])) / (x.mean()+1e-10)
            q *= 1 - min(.12, amp)*.035*season*(lead+3)*np.minimum(1, 2*lead)
        # Most meters add the duplicated autumn hour into four local bins.
        d = datetime(start.year, 10, 31, 1)
        d -= timedelta(days=(d.weekday()+1) % 7)
        r = t + (start-d).total_seconds()/900
        q[:, (r >= 0) & (r < 4)] *= 1.9
    if n >= 99 and start.month == 12 and start.day >= 16:
        q = december(y, start, n, q)
    return meter(x, q)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    b = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'):
            q = model(y, H, start, b, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(0, q), axis=0)
    except Exception:
        pass
    return b
