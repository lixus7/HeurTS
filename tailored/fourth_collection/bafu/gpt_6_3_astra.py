"""Hourly discharge quantiles for the Swiss gauging stations."""
import numpy as np
import base


_P = np.arange(1, 10)[:, None] / 10


def _days(y, limit):
    # Align columns with the first forecast hour.
    return y[-24 * min(limit, len(y) // 24):].reshape(-1, 24)


def _rhine(y, b, h):
    # Smooth out hourly fluctuations, while retaining recent shifts in discharge.
    a = _days(y, 21)
    daily = a.mean(axis=1)
    level = .5 * (np.median(daily[-7:]) + daily[-2:].mean())
    residual = a - daily[:, None]
    noise = residual - residual.mean(axis=0)
    scale = np.sqrt(np.mean(np.var(noise, axis=0, ddof=1)))
    delta = np.clip(level - b[4].mean(), -scale, scale)
    q = b + .9 * (1 - np.exp(-h / 14)) * delta

    # Hourly noise persists. Uncertainty from fresh inflow grows with lead time.
    z = np.array([-1.282, -.842, -.524, -.253, 0, .253, .524, .842, 1.282])
    growth = (1 - np.exp(-h / 48)) * np.where(_P < .5, .5, 1.8)
    spread = z[:, None] * scale * np.sqrt(1 + growth)
    return q + .4 * (spread - (b - b[4]))


def _reuss(y, b, h):
    # A slow lake component underlies faster runoff from the tributaries.
    recent = np.median(y[-6:])
    slow = np.quantile(y[-48:], .25)
    level = min(recent, .5 * (slow + recent))
    peak = np.quantile(y[-72:], .95)
    excess = np.clip(peak / recent - 1.10, 0, .25)
    fall = .025 + .35 * excess
    mid = level * (1 - fall * (1 - np.exp(-h / 44)))
    mid += (recent - level) * np.exp(-h / 18)
    width = np.where(_P < .5, .65, 1.)
    return .25 * b + .75 * (mid + width * (b - b[4]))


def _river(y, b, h, name):
    # Estimate low flow on two time scales. Don't force recovery to an old
    # minimum if the catchment is already drier than that.
    tail = np.median(y[-6:])
    before = min(np.median(y[-24:-12]), np.median(y[-48:-24]))
    falling = np.clip(np.log(before / tail) / .18, 0, 1)
    week = min(np.quantile(y[-168:], .2), tail)
    low = min(np.sqrt(np.quantile(y, .12) * week), tail)
    z = np.log(y / low)

    # Fit recession of log excess from six-hour changes above low flow.
    # A slightly upper quantile discounts intervals containing renewed rain.
    high = z[:-6] > .32
    rate = .015 if name == '2290' else .023
    if high.any():
        k = (z[:-6] - z[6:])[high] / (6 * z[:-6][high])
        rate = (48 * rate + k.size * np.quantile(k, .65)) / (48 + k.size)
        rate = np.clip(rate, .009, .042)

    # Continue a rise only when confirmed over several time scales.
    now = .8 * z[-1] + .2 * z[-2]
    up = max(0, min((z[-1] - z[-4]) / 3, (z[-1] - z[-7]) / 4,
                    z[-1] - z[-2] + .01))
    duration = {'2181': 6, '2290': 10, '2487': 3, '2034': 3}.get(name, 2)
    ramp = 1 - np.exp(-h / duration)
    peak = now + min(up * duration, .75) * ramp
    age = h - duration * min(up / .04, 1) * ramp
    dry = low * np.exp(peak * np.exp(-rate * age * (1.4 - .8 * _P)))

    # Gradually admit new storm runoff. Keep the upper tail even in a dry spell.
    marginal = np.quantile(y, _P)
    wet = .65 * np.maximum(0, marginal - low)
    wet += .35 * np.maximum(0, np.quantile(y[-168:], _P) - low)
    wet *= 1 - .65 * falling * (1 - _P**2)
    q = dry + wet * (1 - np.exp(-h / 60))
    if name in ('2290', '2181') and up > 0:
        rise = (np.exp(-max(0, now)) + .25) * min(up / .035, 1)
        q += rise * dry * ramp * np.exp(-h / 48) * (.5 + 2 * _P**2)
    if name == '2290':
        # Delayed recharge of the Areuse karst spring.
        recharge = np.maximum(np.quantile(y[-72:], .65) - marginal, 0)
        q += recharge * (1 - np.exp(-h / 30)) * np.exp(-h / 90) * _P
        if up > 0:
            # A historical flood should not magnify a small low-flow fluctuation.
            size = np.clip(np.quantile(y, .95), y[-1], 4 * y[-1])
            pulse = min(up / .03, 1) * np.maximum(size - dry, 0)
            q += pulse * (1 - np.exp(-h / 14)) * np.exp(-h / 60) * 2 * _P

    w = .7 - .25 * np.minimum(h / 168, 1) - .22 * _P**3
    if name not in ('2181', '2290'):
        w *= np.clip((now - .15) * 1.5 + .8 * falling, .25, 1)
    return b + w * (q - b)


def _alpine(y, b, h, name):
    # Separate the daily cycle from longer drainage of catchment storage.
    z = np.log(_days(y, 21))
    d = np.median(z, axis=1)
    cycle = np.median(z[-10:] - d[-10:, None], axis=0)
    last = z[-1] - cycle
    anchor = .75 * np.median(last[-8:]) + .25 * d[-1]
    if name == '2321':  # Skip the short evening pulse on the Cassarate.
        anchor = .6 * d[-1] + .4 * np.median(last[10:17])
    low = min(d[-1], np.quantile(d, .15))
    if name == '2262':  # Late-season meltwater supply can decline further.
        low -= np.clip(np.quantile(-np.diff(d), .75), .02, .20)

    # dx/dt = -c*x**2 for discharge in excess of the slow component.
    # Estimate c from daily increments of 1/x, regularised for short histories.
    c = {'2262': .3, '2355': 1., '2321': .15}[name]
    excess = np.maximum(0, np.exp(d - low) - 1)
    fall = np.diff(1 / np.maximum(excess, .03))
    mask = (fall > 0) & (excess[:-1] > .12) & (excess[1:] > .08)
    if mask.any():
        fit = np.clip(fall[mask], c / 3, 3 * c)
        c = np.sqrt(c * np.average(fit, weights=excess[:-1][mask]**2))
    x = max(0, np.exp(anchor - low) - 1)
    mid = np.exp(low + cycle[(h - 1) % 24]) * (1 + x / (1 + c * x * h / 24))
    return .75 * (mid + .75 * (b - b[4])) + .25 * b


def _profile(y, b, h, name):
    # Typical hourly pattern plus a temporary excess over the local plateau.
    a = _days(y, 28)
    daily = np.median(a, axis=1)
    cycle = np.median(a - daily[:, None], axis=0)
    last = np.median((a[-1] - cycle)[-5:])
    slow = np.median(daily[-14:])
    if name == '2500':
        slow = min(np.quantile(y[-48:], .25), last, np.median(daily[-3:]))
    elif name == '2471':
        slow = .5 * (slow + min(last, np.quantile(daily[-5:], .35)))
    slot = (h - 1) % 24
    mid = slow + (last - slow) * np.exp(-h / 14) + cycle[slot]
    hourly = np.quantile(a, _P[:, 0], axis=0)
    spread = hourly - hourly[4]
    if name == '2500':
        spread *= .35
    w = .8 if name == '2500' else .65
    return w * (mid + spread[:, slot]) + (1 - w) * b


def _adjust(y, b, name):
    h = np.arange(1, b.shape[1] + 1)
    if name in ('2632', '2650'):
        # A shut canal has a point mass at zero. Leave room for reopening.
        if np.all(y[-24:] == 0):
            return np.where(_P <= .5, 0., b)
        return b
    if np.min(y) <= 0:
        return b
    if name == '2613':
        return _rhine(y, b, h)
    if name == '2110':
        return _reuss(y, b, h)
    if name in ('2181', '2290', '2034', '2070', '2487', '2437'):
        return _river(y, b, h, name)
    if name in ('2262', '2355', '2321'):
        return _alpine(y, b, h, name)
    if name in ('2500', '2132', '2471', '2156'):
        return _profile(y, b, h, name)
    return b


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        a = np.asarray(y, dtype=float)[-35 * 24:]
        good = np.isfinite(a)
        if len(a) < 168 or not good[-6:].all() or good.mean() < .95:
            return b
        if not good.all():
            a = np.interp(np.arange(len(a)), np.flatnonzero(good), a[good])
        q = _adjust(a, b, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(np.maximum(q, 0), axis=0)
    except Exception:
        pass
    return b
