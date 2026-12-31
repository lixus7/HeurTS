"""Daily npm downloads. Take the holidays out of the history, forecast with refined and without the almanac, put the holidays back as the share of the extra working-day downloads that is lost, and add a little growth."""
import datetime as dt
import numpy as np
import base as B

# Working days: the share of the human part (working day minus weekend) that is lost. Weekends: a direct factor on the log scale.
SHUT = {(9, 7): .23, (10, 12): .13, (11, 2): .01, (11, 11): .04, (11, 24): .02, (11, 25): .07, (11, 26): .31, (11, 27): .34,
        (12, 8): .01, (12, 17): .02, (12, 18): .06, (12, 21): .13, (12, 22): .18, (12, 23): .30, (12, 24): .60, (12, 25): .90}
WEEKEND = {(11, 28): -.04, (11, 29): -.02, (12, 19): -.02, (12, 20): -.05, (12, 26): -.20}
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])
P = dict(drift=.35, obs=.7, shrink=.03, sig=.13, blend=.3)


def effects(y, H, start):
    """Log effect of holidays for every day of the history and the future"""
    n = len(y); D = [start + dt.timedelta(days=i) for i in range(-n, H)]; wd = np.array([d.weekday() for d in D]); L = np.log(np.maximum(y, 1.))
    s = np.array([SHUT.get((d.month, d.day), 0.) for d in D]); e = np.array([WEEKEND.get((d.month, d.day), 0.) for d in D]); off = (s >= .05) | (e < -.03)
    def ratio(i):  # weekend relative to working day at that time
        a = [j for j in range(max(0, min(i, n) - 35), min(n, i + 15)) if not off[j] and np.isfinite(L[j])]
        w = [L[j] for j in a if wd[j] >= 5]; k = [L[j] for j in a if wd[j] < 4]
        return float(np.clip(np.exp(np.median(w) - np.median(k)), .2, .95)) if len(w) > 2 and len(k) > 4 else .45
    h = e.copy()
    for i in np.flatnonzero(s): h[i] = np.log(1 - s[i] * (1 - ratio(i)))
    u = h.copy(); a = b = P['shrink']
    for i in np.flatnonzero(off[:n]):  # holidays that have passed: see how much was really lost
        if not np.isfinite(L[i]): continue
        r = []
        for j, sg in ((i - 7, 1), (i + 7, -1)):
            if not (0 <= j < n) or off[j] or not np.isfinite(L[j]): continue
            v = [sg * (L[t] - L[t - 7 * sg]) for t in range(max(0, i - 3), min(n, i + 4)) if 0 <= t - 7 * sg < n and not off[t] and not off[t - 7 * sg]]
            v = [x for x in v if np.isfinite(x)]; r.append(L[j] + sg * (np.median(v) if len(v) > 1 else 0))
        if r:
            o = float(np.clip(L[i] - np.mean(r), 1.6 * h[i] - .03, .3 * h[i] + .03)); u[i] = P['obs'] * o + (1 - P['obs']) * h[i]
            if s[i] >= .1: a += h[i] * o; b += h[i] ** 2
    u[n:] = h[n:] * np.clip(a / b, .7, 1.4)
    return u, s, off


def growth(z):
    """growth per week over the last weeks (log), comparing the same weekdays"""
    L = np.log(np.maximum(z[-49:], 1.)); d = L[7:] - L[:-7]; d = d[np.isfinite(d)]
    return float(np.clip(np.median(d), -.03, .05)) if len(d) >= 14 else 0.


def recent(z):
    """A simple forecast: shape of the week from the last four weeks (log), level mainly from last week, working days and weekends apart. Returns the next 7 days"""
    X = np.log(np.maximum(z[-28:], 1.)).reshape(4, 7); w = .3 ** np.arange(3, -1, -1.); w /= w.sum(); o = np.zeros(7)
    for c in ([1, 2, 3, 4, 5], [0, 6]):  # the first day is a Sunday
        l = np.nanmedian(X[:, c], 1); o[c] = w @ l + np.nanmedian(X[:, c] - l[:, None], 0)
    return np.exp(o)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        n = len(y); u, s, off = effects(y, H, start); z = y * np.exp(-u[:n])
        q = np.asarray(B.refined(z, H, m, freq), float)
        if P['blend'] and H == 7 and n >= 28 and start.weekday() == 6:
            r = P['blend'] * np.log(recent(z) / q[4])
            if np.isfinite(r).all(): q = q * np.exp(np.clip(r, -.1, .1))
        late = 1. if (start.month, start.day) < (11, 29) else .7 if (start.month, start.day) < (12, 20) else .3  # growth usually slows down at the end of the year
        g = growth(z) * P['drift'] * late
        q = q * np.exp(g + u[n:])
        sig = P['sig'] * np.maximum(s[n:], np.where(off[n:], .25, 0)); d = q - q[4]  # the loss on a holiday is uncertain, so widen the range
        q = q[4] + np.sign(Z)[:, None] * np.sqrt(d ** 2 + (Z[:, None] * sig * q[4]) ** 2)
        q = np.sort(np.maximum(q, 0), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return B.base(y, H, m, freq, start, name)
