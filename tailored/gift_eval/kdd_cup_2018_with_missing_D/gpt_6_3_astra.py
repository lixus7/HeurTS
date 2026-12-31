"""Daily air quality. Fit each station and pollutant at the forecast origin."""
import datetime as dt

import numpy as np

import base


def _week(x, day):
    # London. Estimate Sat/Sun separately against a centred local week.
    u = np.log(x)
    local = np.abs(day[:, None] - day) <= 3
    delta = u - (local @ u) / local.sum(1)
    count = np.bincount(day % 7, minlength=7)
    effect = np.bincount(day % 7, delta, minlength=7) / (count + 10)
    effect[:5] = effect[:5].mean()
    return effect - effect.mean()


def _holiday(x, day, future, g):
    # Estimate only a small part of last Spring Festival's contrast.
    def pulse(r):
        if g in (0, 1):
            return ((r >= -1) & (r <= 0)).astype(float)
        return np.clip((7 - abs(r - 3)) / 4, 0, 1)

    old = dt.date(2017, 1, 28).toordinal()
    new = dt.date(2018, 2, 16).toordinal()
    r = day - old
    inside = pulse(r) == 1
    outside = (pulse(r) == 0) & (abs(r) <= 21)
    if inside.sum() < (2 if g in (0, 1) else 4) or outside.sum() < 10:
        return x, 1.
    ratio = np.median(x[inside]) / np.median(x[outside])
    # Traffic falls, ozone titration weakens; particle spikes are less reliable.
    if g == 2:
        scale = np.clip(ratio, .5, 1.) ** .5
    elif g == 4:
        scale = np.clip(ratio, 1., 1.5) ** .5
    else:
        scale = np.clip(ratio, 1., 3.) ** .25
    return x / scale ** (pulse(r) + pulse(day - new)), scale ** pulse(future - new)


def _cycle(x, day, future, g):
    # Ridge shrinkage favours a solstice-aligned annual cycle for short records.
    def design(d):
        a = (d - dt.date(2017, 6, 21).toordinal()) * (2 * np.pi / 365)
        mat = np.column_stack([np.ones(len(a)), np.cos(a), .5 * np.sin(a)])
        if g == 4:
            mat = np.column_stack([mat, .5 * np.cos(2*a), .25 * np.sin(2*a)])
        elif g == 5:
            # Heating season, with gradual transitions around mid-Nov / mid-Mar.
            winter = (d - dt.date(2017, 1, 15).toordinal() + 182) % 365 - 182
            heat = np.clip((67 - np.abs(winter)) / 14, 0, 1)
            mat = np.column_stack([mat, heat])
        return mat

    z = x if g == 4 else np.log(x)
    a = design(day)
    penalty = 10 * np.eye(a.shape[1])
    penalty[0, 0] = 0
    w = np.ones(len(x))
    for _ in range(3):
        coef = np.linalg.solve(a.T @ (w[:, None] * a) + penalty, a.T @ (w*z))
        err = np.abs(z - a @ coef)
        w = np.minimum(1., (2 * np.median(err) + 1e-8) / (err + 1e-8))
    coef *= .8
    return z - a @ coef, design(future) @ coef


def _forecast(y, H, start, name, b):
    i = int(name[1:])
    # The first 35 stations repeat PM2.5, PM10, NO2, CO, O3, SO2.
    g = (i - 1) % 6 if i <= 210 else 6
    valid = np.isfinite(y) & (y > 0)
    if valid.sum() < 60 or valid[-45:].sum() < 20:
        return b
    x = y[valid]
    age = np.arange(len(y), 0, -1)[valid]
    lead = np.arange(H)
    day = start.toordinal() - age
    future = start.toordinal() + lead
    factor = 1.
    if g == 6:
        effect = _week(x, day - 1)
        x = x * np.exp(-effect[(day - 1) % 7])
        factor = np.exp(effect[(future - 1) % 7])
    elif g in (0, 1, 2, 4):
        x, factor = _holiday(x, day, future, g)

    seasonal = g in (2, 4, 5)
    if seasonal:
        z, trend = _cycle(x, day, future, g)
    else:
        z, trend = x, 0.

    # Pool de-seasonalised observations, preserving skew and missing-day gaps.
    width = 21 if g == 5 else 35
    weights = np.exp(-.5 * (age / width)**2)
    prior = 1. if g == 4 else (0. if seasonal else .15)
    distance = age + lead[:, None] - 365
    past = np.exp(-.5 * (distance / 21)**2)
    # Fade an incomplete prior-year window at the beginning of the record.
    coverage = np.clip((age[0] + lead - 365) / 35, 0, 1)
    weights = weights + prior * coverage[:, None] * past
    order = np.argsort(z)
    w = weights[:, order]
    cdf = (w.cumsum(1) - .5*w) / w.sum(1, keepdims=True)
    levels = np.arange(1, 10) / 10
    values = z[order]
    q = np.stack([np.interp(levels, p, values) for p in cdf], axis=1) + trend
    if seasonal and g != 4:
        q = np.exp(q)
    # Keep the first day, then fade out short-lived weather persistence.
    ramp = np.minimum(lead / 2, 1.)
    share = .4 if g == 2 else .75
    if seasonal:
        share *= min(1., len(x) / 250)
    if g == 2:
        # For traffic-related NO2, adjust the whole blend for the lunar holiday.
        blended = b + share * (q - b)
        return b + ramp * (blended * factor - b)
    q = np.maximum(q * factor, y[valid].min())
    return b + share * ramp * (q - b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = _forecast(np.asarray(y, float), H, start, name, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
