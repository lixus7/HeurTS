"""Combined forecaster. predict(y, H, m, freq) returns the quantiles 0.1 to 0.9 with shape (9, H)."""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = {
    "informed_1": 0.0625,
    "informed_2": 0.0625,
    "informed_3": 0.0625,
    "informed_4": 0.0625,
    "informed_5": 0.0625,
    "informed_6": 0.0625,
    "informed_7": 0.0625,
    "informed_8": 0.0625,
    "developed_1": 0.16666666666666666,
    "developed_2": 0.16666666666666666,
    "developed_3": 0.16666666666666666
}


def _load(name):
    spec = importlib.util.spec_from_file_location("combined_" + name, os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PROGRAMS = {name: _load(name) for name in WEIGHTS}
_combine = _load("combine").combine


def predict(y, H, m, freq):
    y = np.asarray(y, float)[-8192:]
    total = sum(WEIGHTS.values())
    q = sum(np.sort(np.asarray(_PROGRAMS[n].predict(y.copy(), H, m, freq), float), 0) * (w / total) for n, w in WEIGHTS.items())
    return _combine([q], y, H, m, freq, 8)
