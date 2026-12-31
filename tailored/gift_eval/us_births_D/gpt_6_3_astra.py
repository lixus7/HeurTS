import datetime as dt
import numpy as np
from scipy import sparse, linalg, special
import base


def _calendar(origin, w, gap, age):
    """Sparse holiday indicators. Column scales control ridge shrinkage."""
    years = np.arange(origin.year - 1, (origin + dt.timedelta(len(w))).year + 1)
    work = w < 5

    def day(m, d):
        return np.array([(dt.date(int(y), m, d) - origin).days for y in years])

    def weekday(m, d, k=0):
        a = day(m, d)
        return a + (k - a - origin.weekday()) % 7

    rows, values, counts = [], [], []

    def add(dates, size=1, mask=None, scale=gap):
        i = dates[(dates >= 0) & (dates < len(w))]
        if mask is not None:
            i = i[mask[i]]
        rows.append(i)
        values.append(size * scale[i] if scale is not None else np.full(len(i), size))
        counts.append(len(i))

    # Long weekends share a common profile, with holiday-specific deviations.
    mem, labor, thanks = weekday(5, 25), weekday(9, 1), weekday(11, 22, 3)
    july, mon = day(7, 4), weekday(7, 4)
    long_weekend = np.r_[mem, labor, mon[mon - july <= 1]]
    for k in range(-3, 5):
        add(long_weekend + k, 6 if k == 0 else 2)
    for d, lo, hi in [(mem, -5, 4), (labor, -3, 4), (thanks, -4, 6)]:
        for k in range(lo, hi + 1):
            add(d + k, 10 if k == 0 else 4 if k == 1 else 1)
    add(july, 10, work & (w > 0))
    add(july, 2, w == 0)
    add(july + 1, 2, w == 0)
    add(july - 1, 5, w == 4)
    for k in [-3, -2, -1, 1, 2, 3, 4]:
        add(july + k, 1, work)
    add(july - 1, 2, w == 0)
    add(july + 1, 2, w == 4)

    # Christmas and New Year fall on the same weekday. Pool similar dates.
    x = day(12, 25)
    festive = (1 + gap) / 2
    masks = [w == j for j in range(7)]
    for k in range(-10, 12):
        core = -2 <= k <= 8
        add(x + k, 10 if core else 2, work, festive)
        add(x + k, 3 if core else 1, ~work, None)
        if -3 <= k <= 9:
            for mask in masks:
                add(x + k, 1.4, mask, festive)
    for k in [1, 8]:
        add(x + k, 10, masks[0], festive)
        add(x + k + 1, 2, masks[1])
    add(x + 6, 6, masks[4])
    add(x - 2, 4, masks[4])
    add(x - 3, 4, masks[4])

    # Date preferences may change over the years.
    b = np.concatenate([day(m, 13) for m in range(1, 13)])
    add(b, 3, work)
    add(b, 1, work, age)
    add(b, 3, masks[4])
    add(b, 1.5, masks[4], age)
    add(b + 1, .3, work)
    add(np.concatenate([day(m, 31) for m in [1, 3, 5, 7, 8, 10, 12]]), .5, work)
    add(np.concatenate([day(m, m) for m in range(2, 13)]))
    for d in [day(2, 14), day(4, 1), day(10, 31), day(3, 17)]:
        add(d, 3)
        add(d, 3, ~work)
        add(d, 1, work, age)

    # Gregorian Easter for the years in this series.
    a = (19 * (years % 19) + 24) % 30
    b = (2 * (years % 4) + 4 * (years % 7) + 6*a + 5) % 7
    e = day(3, 22) + a + b - 7*((b == 6) & ((a == 29) | ((a == 28) & (years % 19 > 10))))
    leap = day(3, 1)[years % 4 == 0] - 1
    for d in [e-2, e-1, e, e+1, weekday(2, 15), weekday(10, 8), leap]:
        add(d, 3)
    spring = np.where(years >= 1987, weekday(4, 1, 6), weekday(4, 24, 6))
    spring[years == 1974] = day(1, 6)[years == 1974]
    spring[years == 1975] = day(2, 23)[years == 1975]
    add(spring, 3, scale=None)
    add(weekday(10, 25, 6), 3, scale=None)
    data = np.concatenate(values), np.concatenate(rows), np.r_[0, np.cumsum(counts)]
    return sparse.csc_matrix(data, shape=(len(w), len(counts)))


def _model(y, H, start):
    y = y[-4383:]  # about twelve years
    n = len(y)
    t = np.arange(-n, H)
    w = (t + start.weekday()) % 7
    valid = np.isfinite(y) & (y > 0)
    z = np.log(np.where(valid, y, 1.))

    # Local log weekday/weekend contrast proxies the scope for rescheduling.
    def moving(v):
        c = np.r_[0, np.cumsum(v)]
        return c[np.clip(t+n+240, 0, n)] - c[np.clip(t+n-240, 0, n)]

    def mean(mask):
        return moving(z * mask) / moving(valid & mask)

    g = mean(w[:n] < 5) - mean(w[:n] >= 5)
    gap = .25 + .75 * g / g.mean()
    if not np.isfinite(gap).all():
        raise ValueError
    age = t / 3650
    events = _calendar(start.date() - dt.timedelta(n), w, gap, age)

    # Linear splines with two nonzero entries per row.
    row = np.repeat(np.arange(len(t)), 2)

    def basis(v, size, by_weekday=False):
        k = np.floor(v).astype(int)
        f = v - k
        j = np.column_stack((k, k+1)) % size
        if by_weekday:
            j += w[:, None] * size
        data = np.column_stack((1-f, f)).ravel(), (row, j.ravel())
        return sparse.csr_matrix(data, shape=(len(t), size * (7 if by_weekday else 1)))

    past = np.maximum(-t-1, 0)
    p, r = past[0]//24 + 2, past[0]//365 + 2
    u = (t + start.toordinal()) / 365.2425
    A = sparse.hstack([
        basis(past/24, p), basis(past/365, r, True),
        basis(u*36, 36), basis(u*9, 9).multiply(age[:, None]),
        basis(u*5, 5, True), events], format='csr')
    Z = A[:n]
    B = Z.copy()
    B.data *= np.repeat(valid * np.exp(t[:n]/3000), np.diff(B.indptr))
    M = (B.T @ Z).toarray()
    M.flat[::len(M)+1] += 1e-5

    # Penalize changes in level and curvature of the seasonal profiles.
    h = np.arange(p-1)
    M[h, h] += 8
    M[h+1, h+1] += 8
    M[h, h+1] -= 8
    M[h+1, h] -= 8
    q = p
    for size, count, slope, curve in [(r,7,6,10), (36,1,0,2), (9,1,0,2), (5,7,0,7)]:
        D = np.eye(size)
        if not slope:
            D = np.vstack([D, D[:2]])
        D = np.diff(D, axis=0)
        C = np.diff(D, axis=0)
        P = slope * (D.T @ D) + curve * (C.T @ C)
        for _ in range(count):
            M[q:q+size, q:q+size] += P
            q += size
    M[q:, q:] += np.eye(events.shape[1])
    cf = linalg.cho_factor(M.T, lower=True, overwrite_a=True, check_finite=False)
    fit = A @ linalg.cho_solve(cf, B.T @ z, check_finite=False)

    # Forecast variance includes uncertainty in the calendar effects.
    F = A[n:].toarray()
    V = linalg.solve_triangular(cf[0], F.T, lower=True, check_finite=False)
    res = ((z - fit[:n]) * valid)[-4*365:]
    ar = (res[1:] @ res[:-1]) / (res @ res)
    mu = fit[n:] + res[-1] * ar**np.arange(1, H+1)
    sd = np.std(res[valid[-len(res):]]) * np.sqrt(1.05 + 1.2*(V*V).sum(0) + np.arange(H)/90)
    return np.exp(mu + special.ndtri(np.arange(1, 10)/10)[:, None] * sd)


def predict(y, H, m, freq, start, name):
    try:
        q = _model(np.asarray(y, float), H, start)
        if np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
