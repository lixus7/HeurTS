"""Forecast with the programs that language models wrote for one source.

forecast(y, H, m, freq, start, source, name, inside=None)
    y: history of one series, may contain nan    H: number of steps    m: season length in steps    freq: sampling interval
    start: time of the first forecast step, without a time zone, in the time zone given in source.json
    source: folder such as 'fifth_collection/fuelwatch'    name: series name as in source.json
    inside: another forecaster to put inside the programs, a function predict(y, H, m, freq) that returns shape (9, H)
returns the quantiles 0.1 to 0.9 with shape (9, H), averaged over the programs in the folder. Needs NumPy and SciPy.
"""
import datetime as dt
import glob
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import base

_loaded, _past = {}, {}


def _programs(source):
    if source not in _loaded:
        files = sorted(f for f in glob.glob(os.path.join(HERE, source, "*.py")))
        if not files:
            raise FileNotFoundError(source)
        out = []
        for i, f in enumerate(files):
            spec = importlib.util.spec_from_file_location(f"tailored_{len(_loaded)}_{i}", f)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            out.append(module)
        _loaded[source] = out
    return _loaded[source]


def forecast(y, H, m, freq, start, source, name, inside=None):
    base.use(source, inside)
    y, Q = np.asarray(y, float), []
    for program in _programs(source):
        try:
            with np.errstate(all="ignore"):
                q = np.sort(np.asarray(program.predict(y.copy(), H, m, freq, start, name), float), 0)
            if q.shape != (9, H) or not np.isfinite(q).all():
                raise ValueError("not a forecast")
        except Exception:
            q = base.base(y, H, m, freq, start, name)
        Q.append(q)
    return np.mean(Q, 0)


def forecast_with_history(series, first, H, m, freq, per_day, start, source, name, inside=None):
    """For the programs in 'long_horizon_history/', which also read the earlier values of all series.

    series: dictionary from series name to all its values    first: dictionary from series name to the time of its first value
    per_day: number of values per day    The other arguments are those of `forecast`.
    Only values before `start` are used. A program receives the last 720 values of the series, and copies of all series up to midnight before the forecast.
    """
    base.use(source, inside)
    step, midnight = dt.timedelta(days=1) / per_day, dt.datetime.combine(start.date(), dt.time())
    count = lambda k, when: max(0, round((when - first[k]) / step))
    key = (source, id(series), midnight)
    if key not in _past:
        copies = {k: np.array(v[:count(k, midnight)], dtype="float32") for k, v in series.items()}
        for v in copies.values():
            v.flags.writeable = False
        _past.clear()
        _past[key] = dict(series=copies, first=dict(first), freq=freq, per_day=per_day, key=f"{source} {id(series)} {midnight}")
    now = count(name, start)
    y, Q = np.asarray(series[name][max(0, now - 720):now], float), []
    base.history(series, first, step, now)
    try:
        for program in _programs(source):
            try:
                with np.errstate(all="ignore"):
                    q = np.sort(np.asarray(program.predict(y.copy(), H, m, freq, start, name, _past[key]), float), 0)
                if q.shape != (9, H) or not np.isfinite(q).all():
                    raise ValueError("not a forecast")
            except Exception:
                q = base.base(y, H, m, freq, start, name)
            Q.append(q)
    finally:
        base.history()
    return np.mean(Q, 0)
