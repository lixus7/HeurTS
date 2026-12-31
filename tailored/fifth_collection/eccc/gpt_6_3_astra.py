"""Hourly temperature quantiles for the ECCC stations (UTC)."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular
from scipy.special import ndtri
import base


# Approximate latitude, west longitude, long-run annual temperature.
STATIONS = {
    "1015630": (49, 124, 10.3),
    "1057051": (53, 132, 8.8),
    "1096454": (54, 123, 4.5),
    "1128582": (50, 119, 8.6),
    "119BLM0": (58, 130, -0.5),
    "2202102": (62, 121, -1.6),
    "3012209": (54, 113, 4.4),
    "3044923": (49, 110, 5.6),
    "4018642": (52, 105, 2.7),
    "4057165": (52, 107, 3.3),
    "5013117": (51, 100, 1.5),
    "5032951": (51, 97, 3.5),
    "6092920": (46, 82, 6.4),
    "6137154": (42, 82, 9.4),
    "7014160": (46, 73, 6.8),
    "7043BP9": (48, 70, 5.0),
    "7063370": (48, 71, 3.6),
    "8101605": (46, 67, 6.5),
    "8204909": (47, 60, 6.9),
    "8401298": (49, 58, 5.2),
    "8502799": (57, 62, -2.1),
}

Z = ndtri(np.arange(1, 10) / 10)[:, None]
# Mid-month positions in a non-leap year, with January repeated for continuity.
_MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258,
                 288.5, 319, 349.5, 380.5])


def _light(day, latitude):
    """Daily solar energy on a horizontal surface, up to a constant factor."""
    phi = np.deg2rad(latitude)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (day - 80) / 365.25)
    a = np.sin(phi) * np.sin(decl)
    b = np.cos(phi) * np.cos(decl)
    sunset = np.arccos(np.clip(-a / b, -1, 1))
    return a * sunset + b * np.sin(sunset)


def _normal(y, H, start, name, months, good):
    lat, west, annual = STATIONS[name]
    n = len(y)
    t = np.arange(-n, H)
    day = start.timetuple().tm_yday - 1 + (start.hour + t - west / 15) / 24
    # The card stores deviations. Allow for mild damping in the card.
    curve = CubicSpline(_MID, np.r_[months, months[0]], bc_type="periodic")
    season = 1.05 * curve(day)
    x = np.interp(np.arange(n), good, y[good]) - annual - season[:n]

    # Shrink the recent anomaly toward zero. A week of weather is weak
    # evidence for a systematic offset in the station's climatology.
    days = n // 24
    weights = np.exp(np.arange(-days, 0) / 21)
    means = x[-24 * days:].reshape(days, 24).mean(axis=1)
    offset = 0.55 * days / (days + 6) * np.average(means, weights=weights)

    # Remove a centered 24-hour mean before pooling the same UTC hour.
    # Discard the two half-days without a complete averaging window.
    smooth = np.convolve(x, np.r_[0.5, np.ones(23), 0.5] / 24, "valid")
    j = np.arange(12, n - 12)
    weight = np.exp((j - n) / (24 * 21)) * np.isfinite(y[j])
    count = np.bincount(j % 24, weight, minlength=24)

    def by_hour(values):
        total = np.bincount(j % 24, weight * values, minlength=24)
        return total / np.maximum(count, 1e-6)

    shape = by_hour(x[j] - smooth)
    shape -= shape.mean()
    shape = (np.roll(shape, 1) + 2 * shape + np.roll(shape, -1)) / 4
    # Keep the measured phase. Thermal inertia softens the response to
    # shortening days, particularly at the northernmost sites.
    light = (0.04 + _light(day, lat)) ** 0.65
    daily = shape[(n + t) % 24] * light / np.average(light[j], weights=weight)
    normal = annual + season + offset + daily
    winter = np.clip(-2 * season[n] / np.ptp(months), 0, 1)
    return normal, daily, winter


def _forecast(y, H, start, name):
    months = base.CARD[name]["months"]
    good = np.flatnonzero(np.isfinite(y))
    if len(y) < 7 * 24 or len(good) < 6 * 24:
        raise ValueError("Insufficient station history")
    normal, daily, winter = _normal(y, H, start, name, months, good)
    residual = y - normal[:len(y)]
    recent = residual[-30 * 24:]

    # Half the mean squared change over several days estimates the variance
    # after weather systems decorrelate. Pool with a continentality prior.
    def change(lag, default):
        delta = recent[lag:] - recent[:-lag]
        ok = np.isfinite(delta)
        return np.mean(delta[ok] ** 2) if ok.sum() >= 12 else default

    prior_sd = (0.5 + 0.15 * np.ptp(months)) * (1 + 0.45 * winter)
    changes = [change(lag, 2 * prior_sd ** 2) for lag in (36, 48, 72, 96, 120, 144)]
    variance = 0.55 * np.mean(changes) / 2 + 0.45 * prior_sd ** 2
    noise = np.clip(0.12 * change(1, 1.0), 0.025, 0.25)
    fast = np.clip(0.45 * change(3, 4.0) / variance, 0.025, 0.24)

    # Synoptic weather tends to persist longer in the west and in winter.
    # Model slow background, fronts (Matern 3/2), local fluctuations, and
    # changes in the day/night contrast from cloud cover.
    west = STATIONS[name][1]
    tau = (32 if west > 90 else 21) * (1 + 0.35 * winter)
    g = good[-60:]
    past = len(g)
    time = np.r_[g, len(y) + np.arange(H)]
    lag = np.abs(g[:, None] - time)
    v = 1.8 * lag / tau
    cov = variance * (0.12 * np.exp(-lag / 144)
                      + (0.88 - fast) * (1 + v) * np.exp(-v)
                      + fast * np.exp(-lag / 6))
    contrast = 0.5 * daily[time]
    cov += contrast[:past, None] * contrast * np.exp(-lag / 27)
    cov[np.diag_indices(past)] += noise

    # Condition only on actual observations, retaining gaps in the time axis.
    L = np.linalg.cholesky(cov[:, :past])
    cross = solve_triangular(L, cov[:, past:], lower=True)
    state = solve_triangular(L, residual[g], lower=True)
    median = normal[-H:] + cross.T @ state
    var = variance + noise + contrast[past:] ** 2 - np.sum(cross ** 2, axis=0)
    return median + Z * np.sqrt(np.maximum(var, 0))


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
