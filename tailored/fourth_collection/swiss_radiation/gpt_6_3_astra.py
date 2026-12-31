"""Swiss ten-minute global radiation. All times are UTC interval ends."""
from datetime import datetime

import numpy as np
from scipy.special import ndtr

import base


DAY = 144
Q = np.arange(1, 10) / 10
HIGH = {"TIT", "MVE", "ARO", "GRH", "ZER", "ABO"}
SOUTH = {"CIM", "LUG", "VIO"}
VALLEY = {"GLA", "BOL", "SPF"}
# Stations where the sun can be well above the geometric horizon but hidden.
RIDGES = {"ABO", "BOL", "GLA", "GRH", "VIO", "ZER", "SPF", "ARO", "LUG", "MVE"}


def sun(start, steps, name):
    """Sine of elevation, hour angle and irradiance correction for Earth-Sun distance."""
    lat, lon = base.CARD[name]["sun"]
    phi = np.deg2rad(lat)
    # Days from J2000 noon. The sample labelled 12:00 covers 11:50 to 12:00.
    t = (start - datetime(2000, 1, 1, 12)).total_seconds() / 86400 + (steps - .5) / DAY
    mean_lon = np.deg2rad((280.46 + .9856474*t) % 360)
    anomaly = np.deg2rad((357.528 + .9856003*t) % 360)
    lon_sun = mean_lon + np.deg2rad(1.915*np.sin(anomaly) + .020*np.sin(2*anomaly))
    eps = np.deg2rad(23.439 - .0000004*t)
    dec = np.arcsin(np.sin(eps) * np.sin(lon_sun))
    ra = np.arctan2(np.cos(eps)*np.sin(lon_sun), np.cos(lon_sun))
    angle = (t % 1)*2*np.pi + mean_lon - ra + np.deg2rad(lon)
    angle = (angle + np.pi) % (2*np.pi) - np.pi
    height = np.sin(phi)*np.sin(dec) + np.cos(phi)*np.cos(dec)*np.cos(angle)
    return height, angle, 1 + .0334*np.cos(anomaly)


def edge(obs, height, angle, peak, side, target):
    """Estimate first/last direct sun in hour angle, allowing for the lower winter arc."""
    bright = (obs > 700*height) & (height > .08)
    outer = np.max(np.where(bright, side*angle, -np.inf), axis=1)
    ok = (bright.sum(axis=1) >= 6) & (outer > -.8)
    if ok.sum() < 2:
        return np.full_like(target, 1.5)
    x = outer[ok][-15:]
    p = peak[ok][-15:]
    # Clouds shorten a measured window. Fit near the upper envelope and
    # regularize the slope toward 1 radian per unit of peak sine.
    keep = x-p > np.quantile(x-p, .7) - .2
    for _ in range(3):
        u = p[keep] - np.mean(p[keep])
        slope = np.clip((u @ x[keep] + .006) / (u @ u + .006), -.2, 2.4)
        residual = x - slope*p
        intercept = np.quantile(residual, .73)
        keep = np.abs(residual - intercept) < .15
        if not keep.any():
            break
    shift = np.clip(np.quantile(residual[-4:], .8) - intercept, -.16, .08)
    return slope*target + intercept + .5*shift + .015


def terrain(obs, height, angle, peak, future_h, future_a):
    """Soft visibility boundary and local diffuse light behind each ridge."""
    future_peak = np.maximum.reduceat(future_h, np.arange(0, len(future_h), DAY))
    target = np.r_[peak, np.repeat(future_peak, DAY)[:len(future_h)]]
    margin = np.ones_like(height)
    gap = np.full_like(future_h, np.inf)
    diffuse = np.zeros((9, len(future_h)))
    for side in (-1, 1):
        boundary = edge(obs, height, angle, peak, side, target)
        past = boundary[:len(peak), None] - side*angle
        margin = np.minimum(margin, past)
        shaded = (past < -.07) & (height > .045) & np.isfinite(obs)
        coeff = np.array([65, 85, 105, 125, 150, 180, 220, 280, 370])
        if shaded.sum() > 20:
            ratios = obs[shaded] / (height[shaded] + .015)
            coeff = .25*coeff + .75*np.clip(np.quantile(ratios, Q), 0, 600)
        # The eastern ridge can still hide the sun after solar noon.
        distance = boundary[len(peak):] - side*future_a
        use = distance < gap
        diffuse[:, use] = coeff[:, None] * np.maximum(future_h[use] + .015, 0)
        gap = np.minimum(gap, distance)
    return margin, np.clip(.5 + gap/.17, 0, 1), diffuse


def cloud_quantiles(name, obs, clear, good, horizon):
    """Winter cloud prior, station evidence and a short-lived persistence term."""
    # Inversions can leave the Plateau foggy while high sites see direct sun.
    # These are broad prior weights, not estimates of any particular week's weather.
    if name in SOUTH:
        p = .50
    elif name in HIGH:
        p = .39
    elif name in VALLEY:
        p = .30
    else:
        p = .20
    r = np.linspace(.001, 1.4, 300)
    overcast = ndtr(np.log(r / (.19 if name in SOUTH else .245)) / .65)
    broken = np.clip((r - .22) / .75, 0, 1)
    sunny = ndtr((r - .99) / .065)
    cdf = (.8-p)*overcast + .20*broken + p*sunny
    q = np.interp(Q, cdf, r)

    # Several dozen readings within one day are strongly dependent. Shrink
    # by number of usable days, keeping the seasonal prior influential.
    mask = good[-42:]
    days = np.count_nonzero(mask.sum(axis=1) >= 4)
    if days:
        ratio = obs[-42:][mask] / clear[-42:][mask]
        empirical = np.quantile(np.clip(ratio, 0, 1.35), Q)
        q += (days / (days + 180)) * (empirical - q)
    q = q[:, None]
    if good[-1].sum() >= 4:
        last = np.quantile(obs[-1, good[-1]] / clear[-1, good[-1]], Q)
        lead = np.arange(horizon) // DAY
        # Yesterday is most useful for the near-term median. Preserve both tails.
        weight = .25*np.exp(-lead/1.2) * (4*Q[:, None]*(1-Q[:, None]))**2
        q = q + weight*(np.clip(last[:, None], 0, 1.1) - q)
    return q


def twilight(out, obs, height, angle, future_h, future_a):
    """At grazing incidence division by clear-sky radiation is unstable."""
    for side in (-1, 1):
        hist = (side*angle > 0) & (height > -.08) & (height < .2) & np.isfinite(obs)
        use = (side*future_a > 0) & (future_h > -.065) & (future_h < .15)
        knots = np.arange(-.06, .18, .02)
        bins = [obs[hist & (np.abs(height-x) < .014)] for x in knots]
        if not all(len(b) for b in bins):
            continue
        levels = np.stack([np.quantile(b, Q) for b in bins], axis=1)
        w = np.clip((.15 - future_h[use]) / .08, 0, 1)
        for j in range(9):
            local = np.interp(future_h[use], knots, levels[j])
            out[j, use] += w*(local - out[j, use])


def model(y, H, start, name):
    n = len(y) // DAY
    values = np.asarray(y[-DAY*n:], float).reshape(n, DAY)
    solar = sun(start, np.arange(-n*DAY, H), name)
    height, angle, dist = (x[:-H].reshape(n, DAY) for x in solar)
    future_h, future_a, future_dist = (x[-H:] for x in solar)
    dark = np.where((height < -.12) & np.isfinite(values), values, np.nan)
    sample = dark[-14:] if np.isfinite(dark[-14:]).any() else dark
    night = np.nanquantile(sample, Q)[:, None] if np.isfinite(sample).any() else np.zeros((9, 1))
    obs = values - night[4, 0]
    peak = height.max(axis=1)
    central = (height > .7*peak[:, None]) & np.isfinite(obs)
    if name in RIDGES:
        margin, visible, diffuse = terrain(obs, height, angle, peak, future_h, future_a)
        central &= margin > .05
    else:
        visible, diffuse = 1., 0.

    # Haurwitz-type clear sky with weaker optical attenuation at altitude.
    # Select high sun relative to each day so winter days still contribute.
    k = .04 if name in HIGH or name in {"CIM", "VIO"} else .06

    def light(h, distance):
        direct = h * np.exp(-k/np.maximum(.01, h))
        return distance * np.maximum(direct, .29*np.maximum(h+.022, 0))

    clear = light(height, dist)
    scale = 1150.
    if central.sum() >= 20:
        scale = np.clip(np.quantile(obs[central] / clear[central], .88), 1070., 1260.)
    q = cloud_quantiles(name, obs, scale*clear, central, H)
    sunlit = q * scale * light(future_h, future_dist)
    out = visible*sunlit + (1-visible)*diffuse
    twilight(out, obs, height, angle, future_h, future_a)
    return np.sort(np.maximum(night, 0) + np.maximum(out, 0), axis=0)


def predict(y, H, m, freq, start, name):
    try:
        if len(y) >= DAY and np.isfinite(y).any():
            result = model(y, H, start, name)
            if result.shape == (9, H) and np.isfinite(result).all():
                return result
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
