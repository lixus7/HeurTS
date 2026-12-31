"""ETTm1, 15 minute observations. All levels are local to the input window."""
from datetime import timedelta

import numpy as np
from scipy.ndimage import gaussian_filter1d
import base


def _smooth(x):
    return gaussian_filter1d(x, 1, mode="wrap")


def _nights(y, clock, reactive, p, weight):
    # Treat 23:15 through 07:45 as one block. Estimate the two profiles
    # from completed nights, before asking which state we are in now.
    age = (clock + 3) % 96
    end = len(y) - age
    starts = np.arange(end - 96, 0, -96)[::-1]
    blocks = y[starts[:, None] + np.arange(35)]
    jump = .35 if reactive else 1.5
    high = y[starts] - y[starts - 1] > jump
    if high.all() or not high.any():
        return
    lo = blocks[~high].mean(0)
    hi = blocks[high].mean(0)
    if (hi - lo)[:12].mean() < jump * .75:
        return
    alternate = np.mean(high[1:] != high[:-1])
    state = high[-1] if not age else y[end] - y[end - 1] > jump
    if 0 < age < 35:
        ref = hi if state else lo
        delta = np.mean(y[end:end + age][-4:] - ref[:age][-4:])
        left = min(len(p), 35 - age)
        p[:left] = ref[age:age + left] + delta * np.exp(-np.arange(left) / 24)
        weight[:left] = .875
    # A high night is often followed by a low one. Let this evidence
    # decay as we forecast more switches, especially in irregular weeks.
    rate = high.mean()
    strength = np.clip(alternate - .25, 0, .75)
    prob = float(state)
    for i in range((-age) % 96, len(p), 96):
        prob = np.clip(rate - strength * (prob - rate), 0, 1)
        stop = min(i + 35, len(p))
        p[i:stop] = (lo + prob * (hi - lo))[:stop - i]
        weight[i:stop] = .875 * alternate**2


def _outage(y, step, low):
    # A whole day at exactly one reading, after removing calendar repeats.
    edges = np.r_[0, np.flatnonzero(np.diff(y)) + 1, len(y)]
    run = np.argmax(np.diff(edges))
    a, b = edges[run:run + 2]
    if b - a < 96:
        return None
    if b == len(y) and a >= 96:
        # Restart time is unknown. Spread it over the next week.
        recovery = np.minimum(1, step / (7 * 96))
        return y[-1] + recovery * (y[:a].mean() - y[-1]), .75
    if low and len(y) - b > 12:
        return y[max(b, len(y) - 96):].mean(), .5
    return y[-1], 0


def _estimate(y, size, clock, start, name):
    low = name.startswith('low')
    reactive = 'useless' in name
    oil = name == 'oil temperature'
    step = np.arange(size) + 1
    stalled = _outage(y, step, low)
    if stalled is not None:
        return stalled

    changed = False
    if low and reactive:
        # A sustained polarity switch displaces the whole daily profile.
        current = np.median(y[-4:])
        sign = np.sign(current)
        other = y * sign < 0
        if other.sum() >= 4 and abs(current) > .1:
            y = y + sign * 1.6 * other
            changed = True

    days = len(y) // 96
    z = y[-days * 96:].reshape(days, 96)
    slot = (np.arange(96) + clock) % 96
    recent = (.5 if low else .75) ** np.arange(days)[::-1]

    def avg(a):
        return np.average(a, axis=0, weights=recent)

    idx = (step - 1) % 96
    mix = np.full(size, .625)
    decay = 12
    if oil:
        # The thermal cycle peaks later than solar noon.
        shape = gaussian_filter1d(z.mean(0), 3, mode='wrap')
        wave = np.sqrt(2) * shape.std() * np.cos((slot - 65) * np.pi / 48)
        prof = (shape + z.mean() + wave) / 2
    elif low:
        prof = _smooth(.75 * avg(z) + .25 * np.median(z, 0))
        mix[:] = 1 if changed else (.25 if reactive else .5)
    elif reactive:
        daily = z.mean(1)
        shape = z - daily[:, None]
        curve = _smooth((avg(shape) + np.median(shape, 0)) / 2)
        level = (daily + np.median(z - curve, 1)) / 2
        prof = curve + .625 * level[-1] + .375 * avg(level)
        # Carry forward only the part of a three-hour shift that exceeds
        # two standard deviations of ordinary within-day fluctuations.
        delta = np.median(z[-1, -12:] - prof[-12:])
        noise = (shape - curve).std()
        prof += delta - np.clip(delta, -2 * noise, 2 * noise)
        decay = 24
        mix[:] = .375
    else:
        prof = _smooth(.75 * avg(z) + .25 * np.median(z, 0))
        # Use a seasonal daylight prior only if this window shows
        # daytime reverse power flow.
        night = prof[(slot < 20) | (slot >= 76)].mean()
        if z[:, (slot >= 36) & (slot < 64)].min() < 0:
            season = np.cos(2 * np.pi * (start.timetuple().tm_yday - 172) / 365)
            width = 12 + 2 * season
            sun = np.maximum(0, np.cos((slot / 4 - 12.25) * np.pi / width)) ** 1.5
            ref = night - (15 + 2 * season) * sun
            prof += .5 * np.minimum(1, 2 * sun) * (ref - prof)

    resid = z[-1] - prof
    last = (resid[-1] + resid[-4:].mean()) / 2
    p = prof[idx]
    if oil:
        slow = resid[-6:].mean()
        p += slow * np.exp(-step / 96)
        last -= slow
    p += last * np.exp(-step / decay)
    if low:
        _nights(y, clock, reactive, p, mix)
    return p, mix


def _adjust(y, q, start, name):
    size = q.shape[1]
    clock = 4 * start.hour + start.minute // 15
    # The logger repeats the final sample of day 30 for all of day 31.
    # Skip those samples in the history and copy the forecast column
    # as well if the repeated sample has not been observed yet.
    skip = 0
    if start.day == 31:
        skip = min(size, 96 - clock)
        y = y[:len(y) - clock]
        clock = 0
    elif start.day <= 8 and (start - timedelta(days=start.day)).day == 31:
        end = len(y) - (start.day - 1) * 96 - clock
        if end > 0:
            y = np.r_[y[:max(0, end - 96)], y[end:]]

    out = q.copy()
    out[:, :skip] = y[-1]
    if size > skip:
        p, mix = _estimate(y, size - skip, clock, start, name)
        if skip:
            mix = 1
        out[:, skip:] += mix * (p - q[:, skip:].mean(0))
    if not skip:
        for i in range(96 - clock, size, 96):
            if (start + timedelta(minutes=15 * i)).day == 31:
                out[:, i:i + 96] = out[:, i - 1:i]
    return out


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        out = _adjust(np.asarray(y, float), q, start, name)
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
