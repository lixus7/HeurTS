"""Daily dispatch counts by district, indexed by local calendar date."""
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10)[:, None] / 10)


def _exposure(start, n, H):
    # UTC labels denote local dates, so attach the zone without shifting dates.
    midnight = start.replace(tzinfo=ZoneInfo("America/New_York"))
    offsets = [(midnight + timedelta(days=i)).utcoffset().total_seconds()
               for i in range(-n, H + 1)]
    return 1 - np.diff(offsets) / 86400


def _counts(y, H, m, freq, start, name):
    # Keep the supplied seasonal and special-day corrections in both directions.
    exposure = _exposure(start, len(y), H)
    z, _, restore = base._A.prepare(
        y / exposure[:-H], H, m, freq, start, base.INDEX_TZ, base.CARD[name]
    )
    n = len(z) // 7
    weeks = z[-7 * n:].reshape(n, 7).copy()
    good = np.isfinite(weeks)
    if n < 4 or np.min(good.sum(axis=0)) < 3:
        raise ValueError("Insufficient weekday history")

    # Whole weeks align column zero with the first forecast weekday.
    dow = (start.weekday() + np.arange(7)) % 7
    typical = np.mean(weeks[good])
    unit = np.sqrt(typical)
    weeks = np.clip(weeks, typical - 2.5 * unit, typical + 2.5 * unit)
    days = np.where(good, weeks, 0).sum(axis=0) / good.sum(axis=0)
    weeks = np.where(good, weeks, days)
    weights = np.exp2(np.arange(-n, 0) / 3)
    level = np.average(weeks.mean(axis=1), weights=weights)

    # July-August pooled pattern in units of count noise. Estimate the
    # between-district weekend contrast separately from individual weekdays.
    common = np.array([0, 0, 0, 0, 1, 1, -2])[dow] * (unit / 3)
    residual = days - days.mean() - common
    weekend = (dow >= 5).astype(float) - 2 / 7
    contrast = weekend * (weekend @ residual) / (weekend @ weekend)
    mu = (level + common + n / (n + 3) * contrast
          + n / (n + 42) * (residual - contrast))
    mu *= exposure[-H:]

    # Modest overdispersion and a small right-skew correction for counts.
    spread = 1.15 * np.sqrt(mu)
    quantiles = mu + spread * _Z + 0.25 * (_Z**2 - 1)
    return restore(quantiles)


def predict(y, H, m, freq, start, name):
    try:
        if H == 7 and m == 7 and freq == 'D':
            q = _counts(np.asarray(y, float), H, m, freq, start, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
