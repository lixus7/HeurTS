"""Daily riders and vehicles of the MTA. First replace holidays and single unusual days (storms and the like) in the history by normal days, then forecast a normal week, and finally multiply each day by its holiday factor."""
import datetime as dt
import numpy as np
import base

NAMES = ('Subway', 'Bus', 'LIRR', 'MNR', 'SIR', 'AAR', 'BT', 'CBD Entries')
D = dt.date
# Every special day: (reference day, eight factors). S = normal day of the same weekday, U = normal Sunday, A = normal Saturday. BT and CBD always refer to the same weekday. All of this is common sense about ratios and contains no levels.
EVENTS = {
    D(2026, 11, 1):  ('S', (1.16, .95, 1.13, 1.12, 1.10, .97, .91, .90)),  # marathon, bridges and roads closed, and this day has 25 hours
    D(2026, 11, 3):  ('S', (.93, .88, .96, .96, .86, .94, 1.00, .965)),  # election day, no school
    D(2026, 11, 11): ('S', (.865, .83, .92, .93, .78, .83, .97, .945)),  # Veterans Day
    D(2026, 11, 25): ('S', (.86, .88, .90, .90, .80, .88, 1.015, .945)),
    D(2026, 11, 26): ('U', (.83, .78, 1.00, .93, .75, .69, .86, .74)),  # Thanksgiving
    D(2026, 11, 27): ('A', (.95, .99, 1.10, 1.07, 1.00, .99, .91, .90)),
    D(2026, 11, 28): ('S', (.92, .90, 1.00, 1.00, .86, .93, .97, .965)),
    D(2026, 11, 29): ('S', (.94, .93, 1.04, 1.02, .93, .96, 1.03, .985)),
    D(2026, 12, 21): ('S', (.935, .94, .93, .93, .90, .96, 1.00, 1.00)),
    D(2026, 12, 22): ('S', (.92, .92, .90, .90, .88, .94, 1.00, .99)),
    D(2026, 12, 23): ('S', (.85, .86, .84, .84, .78, .88, 1.005, .95)),
    D(2026, 12, 24): ('S', (.61, .60, .66, .64, .47, .67, .88, .84)),
    D(2026, 12, 25): ('U', (.67, .64, .62, .60, .60, .61, .73, .70)),  # Christmas Day
    D(2026, 12, 26): ('S', (.82, .76, .86, .84, .72, .80, .90, .87)),
}
SHOP = {}  # December weekends of shopping and sightseeing: divided out of the history and multiplied back into the forecast
for _d in (5, 12, 19):
    SHOP[D(2026, 12, _d)] = (1.06, 1., 1.12, 1.10, 1.02, 1., 1., 1.)
    SHOP[D(2026, 12, _d+1)] = (1.05, 1., 1.10, 1.08, 1.02, 1., 1., 1.)
LAST = D(2026, 10, 12)  # holidays up to this day are left to the almanac (the start of school in September is a step, so the weeks around it cannot fill a gap)
HALLOWEEN = D(2026, 10, 31)
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])


def clean(y, start, name, i, lim=.15, k0=3):
    """Holidays after the end of October and single unusual days (storms) -> median of the nearest normal days of the same weekday. A whole week that moves together (start of school, new season) is not unusual. Only falls count, since a jump up is mostly the start of school."""
    n = len(y); days = [start.date()+dt.timedelta(j-n) for j in range(n)]; L = np.log(np.maximum(y, 1.)); L[~np.isfinite(y)] = np.nan
    for j, d in enumerate(days):
        if d in SHOP: L[j] -= np.log(SHOP[d][i])
    card = {d for d in (base.CARD.get(name) or {}).get('days', {}) if d <= LAST}
    keep = np.array([d in card for d in days]); bad = np.array([d == HALLOWEEN or d in EVENTS or d in card for d in days]) | ~np.isfinite(L)

    def near(j, k=k0):
        c = sorted((abs(b-j), b) for b in range(j % 7, n, 7) if b != j and not bad[b])[:k]
        return np.median([L[b] for _, b in c]) if len(c) >= 2 else np.nan
    for _ in range(2):
        r = np.array([L[j]-near(j) for j in range(n)]); r2 = np.where(bad, np.nan, r); e = np.full(n, np.nan)
        for j in range(n):
            w = np.r_[r2[max(0, j-4):j], r2[j+1:j+5]]; w = w[np.isfinite(w)]
            if len(w) >= 3: e[j] = r[j]-np.median(w)  # subtract the rise or fall of the whole week
        wk = np.array([d.weekday() >= 5 for d in days]); hit = np.zeros(n, bool)
        for g in (wk, ~wk):
            v = np.abs(e[g & ~bad]); v = v[np.isfinite(v)]
            if len(v) > 5: hit |= g & (e < -max(lim, 5*np.median(v)))
        bad = bad | hit
    bad = bad & ~keep; out = L.copy()
    for j in np.flatnonzero(bad):
        m = near(j)
        if np.isfinite(m): out[j] = m
    return np.where(np.isfinite(out), np.exp(out), y), bad


def plain(x, H, m, freq, start, name):
    """A normal week: the general program with the seasonal curve. The almanac covers only holidays up to 12 October"""
    card = base.CARD.get(name)
    if card is None: return base.refined(x, H, m, freq)
    return np.sort(np.asarray(base._A.forecast(base.refined, x.copy(), H, m, freq, start, base.INDEX_TZ, {**card, 'days': {d: v for d, v in card['days'].items() if d <= LAST}}), float), 0)


def mine(y, H, m, freq, start, name):
    i = NAMES.index('CBD Entries' if name == 'CRZ Entries' else name); x, bad = clean(y, start, name, i); q = plain(x, H, m, freq, start, name)
    days = [start.date()+dt.timedelta(j) for j in range(H)]; out = q.copy(); wd = np.array([d.weekday() for d in days])
    for j, d in enumerate(days):
        if d in EVENTS:
            ref, f = EVENTS[d]; r = {'S': d.weekday(), 'U': 6, 'A': 5}[ref if i < 6 else 'S']; k = np.flatnonzero(wd == r); a = j if r == d.weekday() else k[0]
            f = f[i]; med = q[4, a]*f; s = np.log(np.maximum(q[8, a], 1)/np.maximum(q[0, a], 1))/2.5632
            out[:, j] = med*np.exp(Z*np.hypot(s, .02+.10*min(abs(np.log(f*q[4, a]/q[4, j])), .5)))  # the further from normal, the less certain
        elif d in SHOP: out[:, j] = q[:, j]*SHOP[d][i]
    return np.sort(out, 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = mine(y, H, m, freq, start, name)
        if q.shape == (9, H) and np.isfinite(q).all() and (q > 0).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
