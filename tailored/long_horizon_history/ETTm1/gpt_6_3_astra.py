"""Quarter-hourly transformer loads."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from datetime import timedelta
import base

_cache = {}
D = 96
NIGHT = 8*4 + 3  # 23:15 through 07:45


def _nights(y, clock, reactive, p, weight):
    age = (clock+3) % D
    end = len(y)-age
    starts = np.arange(end-D, 0, -D)[::-1]
    blocks = y[starts[:, None] + np.arange(NIGHT)]
    jump = .35 if reactive else 1.5
    high = y[starts]-y[starts-1] > jump
    if high.all() or not high[-7:].any():
        return
    hi = blocks[high].mean(0)
    lo = blocks[~high].mean(0)
    if (hi-lo)[:12].mean() < jump*.75:
        return
    state = high[-1] if not age else y[end]-y[end-1] > jump
    if 0 < age < NIGHT:
        ref = hi if state else lo
        delta = np.mean(y[end:end+age][-4:] - ref[:age][-4:])
        left = min(len(p), NIGHT-age)
        p[:left] = ref[age:age+left] + delta*np.exp(-np.arange(left)/24)
        weight[:left] = .875
    rate = high.mean()
    # Only propagate negative lag-one correlation (alternating nights).
    strength = np.clip(-np.mean((high[1:]-rate)*(high[:-1]-rate))/(rate*(1-rate)), 0, .875)
    confidence = .75 if reactive else .875 * np.mean(high[1:] != high[:-1])**2
    prob = float(state)
    for i in range((-age)%D, len(p), D):
        prob = np.clip(rate-strength*(prob-rate), 0, 1)
        stop = min(i+NIGHT, len(p))
        p[i:stop] = (lo + prob*(hi-lo))[:stop-i]
        weight[i:stop] = confidence


def _learn(past):
    # Keep the last two weeks of operating days. Today's observations
    # arrive separately in y and cannot be cached by date.
    info = {}
    for name, raw in past['series'].items():
        if name.startswith('oil'):
            continue
        x = np.asarray(raw, float).reshape(-1, D)
        z = x[np.ptp(x, axis=1) > 0]
        jump = 0
        if name == 'low useless load':
            y = z.ravel()
            sizes = abs(np.diff(y))[np.diff(y < 0)]
            if (sizes > 1).any():
                jump = np.median(sizes[sizes > 1])
        drop = 0
        if 'useful' in name and not name.startswith('low'):
            w = z[-96:]
            reverse = w[:, 36:64].min(1) < 0
            if reverse.any():
                gap = w[:, :20].mean(1) - w[:, D//2-8:D//2+8].mean(1)
                drop = gap[reverse].mean()
        info[name] = z[-14:].flatten(), jump, drop
    return info


def _smooth(x):
    return gaussian_filter1d(x, 1, mode='wrap')


def _outage(y, step, low):
    # A whole day at exactly one reading, after removing calendar repeats.
    edges = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
    run = np.argmax(np.diff(edges))
    a, b = edges[run:run + 2]
    if b - a < D:
        return None
    if b == len(y) and a >= D:
        recovery = np.minimum(1, step / (7 * D))
        return y[-1] + recovery * (y[:a].mean() - y[-1]), .75
    if low and len(y) - b > 12:
        return y[max(b, len(y) - D):].mean(), .5
    return y[-1], 0


def _estimate(y, clock, step, start, name, info):
    low = name.startswith('low')
    reactive = 'useless' in name
    clean, jump, drop = info
    today = y[-clock:] if clock else y[:0]
    # Use a single input for exact run lengths, including across midnight.
    recent = y
    if start.day <= 8 and (start - timedelta(days=start.day)).day == 31:
        end = len(recent) - (start.day - 1)*D - clock
        if end > 0:
            recent = np.r_[recent[:max(0, end-D)], recent[end:]]
    stalled = _outage(recent, step, low)
    if stalled is not None:
        return stalled

    x = np.r_[clean, today][-14*D:]
    changed = False
    if jump:
        # Compare previous days in the same switching state as the last hour.
        sign = np.sign(np.median(x[-4:]))
        other = x*sign < 0
        if other.sum() >= 4 and sign:
            x[other] += sign*jump
            changed = other[-7*D:].any()

    z = x.reshape(-1, D)
    slot = (np.arange(D) + clock) % D
    idx = (step - 1) % D
    mix = .75 - .5*np.exp(-step/(2*D))
    weights = (.5 if low else .75) ** np.arange(len(z))[::-1]

    def avg(a):
        return np.average(a, axis=0, weights=weights)

    season = np.cos(2*np.pi*(start.timetuple().tm_yday - 172)/365)
    sun = np.maximum(0, np.cos((slot-49)*np.pi/(48+8*season)))**1.5
    if reactive and not low:
        # A changing reactive baseline under a recurring daily pattern.
        daily = z.mean(1)
        shape = z - daily[:, None]
        curve = _smooth((avg(shape) + np.median(shape, 0))/2)
        level = (daily + np.median(z - curve, 1))/2
        prof = curve + .625*level[-1] + .375*avg(level)
        delta = np.median(z[-1, -12:] - prof[-12:])
        noise = (shape - curve).std()
        shift = delta - np.clip(delta, -2*noise, 2*noise)
        e = z[-1] - prof - shift
        last = (e[-1] + e[-4:].mean())/2
        amp = .75*last*sun[-4:].mean()
        p = prof[idx] + shift*np.exp(-step/(7*D))
        p += amp*sun[idx]*np.exp(-step/D)
        p += (last-amp*sun[-1])*np.exp(-step/48)
        return p, .25 if name.startswith('high') else .375

    if low:
        prof = _smooth(.75*avg(z) + .25*np.median(z[-7:], 0))
        mix[:] = 1 if changed else (.25 if reactive else .5)
    else:
        prof = _smooth(avg(z))
        if z[-7:, (slot >= 36) & (slot < 64)].min() < 0:
            night = prof[(slot < 20) | (slot >= D-20)].mean()
            mid = _smooth((z.min(0)+z.max(0))/2)
            prev = np.cos(2*np.pi*(start.timetuple().tm_yday - 172 - 48)/365)
            # Average the seasonal prior with the observed night-noon gap
            # translated from the centre of the trailing window to today.
            depth = (15 + 2*season + drop + 2*(season-prev))/2
            ref = night - depth*sun
            prof += np.minimum(1, 2*sun)*((mid+ref)/2-prof)
        else:
            sun *= 0
            mix[:] = .25

    resid = z[-1] - prof
    last = (resid[-1] + resid[-4:].mean())/2
    p = prof[idx]
    decay = 12
    if not low:
        w = np.exp(np.arange(-D, 0)/20) * sun
        amp = (w @ resid) / (.5 + w @ sun)
        p += amp * sun[idx] * np.exp(-step/D)
        last -= amp * sun[-1]
        age = (clock+3)%D
        if 0 < age < NIGHT:
            decay = np.where(step <= NIGHT-age, 48, decay)
    p += last * np.exp(-step/decay)
    if low:
        _nights(x if reactive else x[-7*D:], clock, reactive, p, mix)
    return p, mix


def _adjust(y, q, start, name, past):
    key = past['key']
    if key not in _cache:
        _cache.clear()
        _cache[key] = _learn(past)
    if name.startswith('oil'):
        return q
    size = q.shape[1]
    clock = start.hour*4 + start.minute//15
    skip = min(size, D-clock) if start.day == 31 else 0
    # All four quarters of every hour on day 31 repeat the day-30 close.
    out = q.copy()
    out[:, :skip] = y[-1]
    if size > skip:
        step = np.arange(1, size-skip+1)
        if skip:
            y = y[:len(y)-clock]
        p, mix = _estimate(y, 0 if skip else clock, step, start, name, _cache[key][name])
        if skip:
            mix = 1
        out[:, skip:] += mix * (p - q[:, skip:].mean(0))
    for i in range(D-clock, size, D):
        if (start + timedelta(minutes=15*i)).day == 31:
            out[:, i:i+D] = out[:, i-1:i]
    return out


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        out = _adjust(np.asarray(y, float), q, start, name, past)
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
