"""The corrected forecaster: the refined forecaster followed by the corrections in corrections/. predict(y, H, m, freq) returns the quantiles 0.1 to 0.9 with shape (9, H)."""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, *path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_refined = _load('refined_forecaster', '..', 'refined', 'forecaster.py')
_corrections = _load('corrections_for_any_forecaster', '..', '..', 'corrections', 'correct.py')


def predict(y, H, m, freq):
    return _corrections.correct(y, _refined.predict(y, H, m, freq), H, m, freq)
