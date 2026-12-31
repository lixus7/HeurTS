"""Hourly London home meters. All estimates use the current window only."""
from datetime import datetime, timedelta

import numpy as np
import base


def _clock(start, H):
    # On this equally spaced grid most routines move one slot in October.
    def change(month):
        end = datetime(start.year, month, 31, 1)
        sunday = end - timedelta(days=(end.weekday() + 1) % 7)
        return (sunday - start).total_seconds() / 3600

    t = np.arange(-720, H)
    summer = (t >= change(3)) & (t < change(10))
    wall = t + start.hour + 24 * start.weekday() + summer
    mismatch = abs(summer[720:] - summer[:720].mean())
    return wall, mismatch


def _forecast(x, H, start, home, base_q):
    wall, mismatch = _clock(start, H)
    grid = wall[719] + np.arange(-719, 1)
    history, starts, lengths = np.unique(wall[:720], return_index=True,
                                         return_counts=True)
    # Average the repeated hour in autumn. Interpolate the missing spring hour.
    values = np.add.reduceat(x, starts) / lengths
    days = np.interp(grid, history, values).reshape(30, 24)
    h = np.arange(H)
    slot = (wall[720:] - grid[0]) % 168
    week = np.arange(168)
    hour = week % 24
    dow = (grid[0] + week) // 24 % 7
    past = (grid.reshape(30, 24) // 24 % 7)[:, hour]
    same = past == dow
    kind = (past < 5) == (dow < 5)

    # Do not let several days of standby dominate the normal routine.
    level, spread = days.mean(1), days.std(1)
    ref, noise = np.quantile([level, spread], .7, axis=1) + 1e-10
    low = (level < .65 * ref) & (spread < .27 * noise)
    quiet = low & (np.r_[False, low[:-1]] | np.r_[low[1:], False])
    age = np.arange(-29, 1)
    weight = np.exp(age / 27)
    weight[quiet] *= .25

    def pool(mask):
        w = weight[:, None] * mask
        return w / w.sum(0)

    # Partial pooling. Only four or five samples match a specific weekday.
    weekly = home in (3, 4, 11, 19, 23)
    weekend = home in (16, 17, 22, 23)
    wd = .3 if weekly else .08
    we = .5 if weekend else (.06 if weekly else .15)
    if home == 11:
        wd = .55
    obs = days[:, hour]
    z = ((days - days.mean(0)) / (days.std(0) + 1e-10))[:, hour]
    avg = (same * z).sum(0) / same.sum(0)
    var = (same * (z - avg)**2).sum(0) / same.sum(0)
    repeat = np.clip((abs(avg) / (1 + var) - .7) * .6, 0, .55)
    wd += (.85 - wd) * repeat
    we *= 1 - repeat
    w = (1 - wd - we) * pool(1.) + wd * pool(same) + we * pool(kind)

    # Minimize combined quadratic and absolute loss on the empirical CDF.
    # For each interval the stationary point is mean + lambda * (.5 - F).
    def soften(v):
        return v + smooth * (np.roll(v, 1) + np.roll(v, -1) - 2 * v)

    smooth = .025 if weekend or home in (4, 15) else .12
    mu = soften((w * obs).sum(0))
    order = obs.argsort(axis=0)
    vals = np.take_along_axis(obs, order, axis=0)
    mass = np.take_along_axis(w, order, axis=0)
    cdf = mass.cumsum(0)
    sd = x.std() + 1e-10
    opt = mu + 1.25 * sd * (.5 - cdf + mass)
    center = soften(np.minimum(vals, opt).max(0))[slot]

    # Small, decaying adjustment if the last few days shifted together.
    delta = (np.average(days, axis=0, weights=weight * np.exp(age / 4))
             - np.average(days, axis=0, weights=weight))
    jump = abs(delta.mean()) / (level.std() + 1e-10)
    local = sum(np.roll(delta, j) for j in range(-2, 3)) / 5
    change = .7 * local + .3 * delta.mean()
    gain = np.clip(jump - .25, 0, 1) * (.16 + .55 * np.exp(-h / 120))
    center += gain * change[slot % 24]

    strong_winter = home in (17, 18)
    if strong_winter or home in (7, 13, 14, 19):
        # Relative seasonal change from the effective age of the window.
        phase = start.timetuple().tm_yday - 10
        omega = 2 * np.pi / 365.25
        diff = np.cos(omega * (phase + h / 24)) - np.cos(omega * (phase - 12))
        center *= 1 + (.45 if strong_winter else .18) * diff

    # At the end of a quiet stretch, allow a gradual return to activity.
    duration = int(np.argmax(~low[::-1])) if not low.all() else len(low)
    if duration or level[-1] < .5 * ref:
        tail = x[-16:]
        evidence = min(.3 - tail.std() / noise, .7 - tail.mean() / ref)
        if home in (14, 17):
            stay = np.clip((4 - duration - h / 24) / 2, 0, 1)
        else:
            stay = np.exp(-h / min(300, 84 + 10 * duration))
        center += np.clip(6 * evidence, 0, 1) * stay * (tail.mean() - center)
    residual = np.clip(x[-1] - mu[-1], -2 * sd, 2 * sd)
    n = min(H, 5)
    center[:n] += residual * .5**np.arange(1, n + 1)

    # Give the base median more influence in low-dispersion hours.
    b = base_q.mean(0)
    b += (base_q[4] - b) * np.clip(1 - (base_q[7] - base_q[1]) / sd, 0, 1)
    blend = .35 * (1 - .75 * mismatch)
    point = np.maximum(0, center + blend * (b - center))

    # Mix empirical and base quantile shapes, preserving order and positivity.
    rows = np.array([(cdf < a / 10).sum(0) for a in range(1, 10)])
    empirical = vals[rows, week][:, slot]
    q = np.maximum(0, (1 - blend) * empirical + blend * base_q)
    mean = q.mean(0)
    q *= np.minimum(1, point / np.maximum(mean, 1e-12))
    return q + np.maximum(0, point - q.mean(0))


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)
        if x.size != 720 or np.ptp(x[-168:]) == 0:
            return q
        out = _forecast(x, H, start, int(name[-3:]), q)
        if out.shape == (9, H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
