"""What every tailored program imports.

refined(y, H, m, freq) sees the history alone. base(y, H, m, freq, start, name) also uses the almanac page of the series.
Both return the quantiles 0.1 to 0.9 with shape (9, H). `use` selects the source and the forecaster inside, which is the refined forecaster unless another one is given.
"""
import datetime as dt
import importlib.util
import json
import os
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, *path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_A = _load("almanac_for_tailored", "..", "almanac", "almanac.py")
_R = None
INDEX_TZ, CARD, SCALE, _FREQ, _WEEK, _OLDER = "UTC", {}, None, None, None, False
_LONG = None


def history(series=None, first=None, step=None, now=None, length=8192):
    """Let `base` see up to `length` values before the forecast, although a program passes only the last 720 of them. Without arguments: back to normal."""
    global _LONG
    _LONG = None if series is None else (series, first, step, now, length)


def _longer(y, start, name):
    series, first, step, now, length = _LONG
    if name not in series:
        return y
    end = min(now, round((start - first[name]) / step))
    begin = max(0, end - length)
    if end - len(y) > begin:
        y = np.concatenate([np.asarray(series[name][begin:end - len(y)], float), y])
    return y


def use(source, inside=None):
    """source: folder such as 'fifth_collection/fuelwatch'. inside: any function predict(y, H, m, freq) that returns shape (9, H)."""
    global _R, INDEX_TZ, CARD, SCALE, _FREQ, _WEEK, _OLDER
    with open(os.path.join(HERE, source, "source.json"), encoding="utf-8") as f:
        info = json.load(f)
    pages = [dict(p, months=np.array(p["months"]), sun=tuple(p["sun"]) if p["sun"] else None,
                  days={dt.date.fromisoformat(d): (np.array(a), b) for d, (a, b) in p["days"].items()}) for p in info["pages"]]
    INDEX_TZ, CARD = info["index_time_zone"], {k: pages[i] for k, i in info["page_of_series"].items()}
    _OLDER, SCALE, _FREQ, _WEEK = "page_frequency" in info, info.get("scale_of_series"), info.get("page_frequency"), info.get("page_weekday")
    if inside is None:
        inside = _load("refined_for_tailored", "..", "forecasters", "refined", "forecaster.py").predict
    _R = types.SimpleNamespace(predict=inside)


def _raw(y, H, m, freq, name):
    mu, sd = SCALE.get(name, (0.0, 1.0)) if SCALE else (0.0, 1.0)
    y = np.asarray(y, float)[-8192:] if _OLDER else np.asarray(y, float)
    with np.errstate(all="ignore"):
        return np.sort(np.asarray(_R.predict((y - mu) / sd if SCALE else y.copy(), H, m, freq), float), 0) * sd + mu


def refined(y, H, m, freq, name=None):
    return _raw(y, H, m, freq, name)


def base(y, H, m, freq, start, name):
    page = CARD.get(name)
    if not _OLDER:
        with np.errstate(all="ignore"):
            return np.sort(np.asarray(_A.forecast(_R.predict, np.asarray(y, float).copy(), H, m, freq, start, INDEX_TZ, page), float), 0)
    y = np.asarray(y, float)
    if _LONG is not None:
        y = _longer(y, start, name)
    if page is None:
        return refined(y, H, m, freq, name)
    middle = start if _WEEK is None else start + dt.timedelta((_WEEK - start.weekday()) % 7 - 3)
    with np.errstate(all="ignore"):
        z, steps, back = _A.prepare(y, H, m, _FREQ, middle, INDEX_TZ, page)
        q = np.sort(np.asarray(back(_raw(z, steps, m, freq, name)), float), 0)
        top = float(np.nanmax(np.abs(y)))
    if not np.isfinite(q).all() or top > 0 and np.abs(q).max() > 100 * top:
        q = refined(y, H, m, freq, name)
    return q


def _b0(y, H, m, freq, start, name):
    """`base` with the passed values alone, also while `history` is in use. Some programs with long histories call it."""
    global _LONG
    kept, _LONG = _LONG, None
    try:
        return base(y, H, m, freq, start, name)
    finally:
        _LONG = kept
