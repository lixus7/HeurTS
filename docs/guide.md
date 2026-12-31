# Guide

The file `heurts.py` in the main folder offers the general and the tailored programs in one import and keeps NumPy on one core. With the imports in this guide, set the environment variable `OPENBLAS_NUM_THREADS=1` on a machine with many cores.

This repository holds **HeurTS**, a set of forecasting programs that large language models wrote as source code. They store no trained weights. About thirty constants of the general program were set by a small automatic search on practice series (in `forecasters/refined/best13/B8/members/replay1.py` and `replay2.py`), and its accuracy hardly changes when most of them are set back to default values. They need NumPy and SciPy and run on one CPU core.

* The **general program**, HeurTS-General, forecasts any time series from its history alone.
* A **tailored program** serves one dataset. The language model reads the past of the dataset, adds what it knows about the source, and writes a few kilobytes of code that improve the general program. HeurTS-Tailored is the average of two such programs, one by Claude Opus 5.6 and one by gpt-6.3-astra.
* Most tailored programs also work around another forecaster, such as Chronos-2, without any change. The others forecast on their own.

## Results

The table gives the difference in error to Chronos-2 in percent. Negative values mean that the written programs are more accurate.

| Test | History | HeurTS-General | HeurTS-Tailored |
|---|---|---|---|
| Eleven standard datasets, long horizons (MSE) | 720 steps | −6.4 | −33.3 |
| | longest | −7.8 | −18.0 |
| Seven additional datasets, long horizons (MSE) | 720 steps | +1.4 | −10.1 |
| | longest | +3.5 | −10.6 |
| GIFT-Eval (MASE / CRPS) | up to 8,192 steps | +2.3 / +2.8 | −5.9 / −7.6 |
| 54 public sources, recorded after the knowledge cutoff (MASE / CRPS) | up to 8,192 steps | −1.9 / −1.9 | −12.8 / −15.2 |

In the rows with the longest history, Chronos-2 and the general program read 8,192 steps, which is the most that Chronos-2 accepts. The tailored programs read the whole past up to the day of the forecast.

The language models read the past of each dataset, up to the start of the test, before they wrote its program. Chronos-2 sees only the history that comes with each forecast. On the 54 recent sources, the tailored programs also have a lower error than Chronos-3 Large, by 7.7% in MASE and 9.6% in CRPS. When Chronos-3 Large has the almanac as well, the lead is 1.6% and 2.1%, which is not significant on the last 24 sources alone or without the week of Christmas. Some programs forecast on their own and never use the forecaster inside. Placed around six pretrained models that have the almanac, the 52 programs by Claude Opus 5.6 that use it lower the error of each model by 2.1% to 9.1%. The scores of each dataset are in `results/`.

## Forecast any series

```python
import sys
import numpy as np

sys.path.insert(0, "forecasters/refined")
from forecaster import predict

y = 100 + 20 * np.sin(np.arange(720) * 2 * np.pi / 24)
q = predict(y, H=168, m=24, freq="H")
print(q.shape)  # (9, 168)
```

`y` is the history of one series and may contain missing values. `H` is the number of steps to forecast, `m` the length of the season in steps, and `freq` the sampling interval. Write it without a suffix, for example `5T`, `H`, `D`, `W`, `M`, `Q` or `A`. The result holds the quantiles from 0.1 to 0.9.

The general program is in the folder `forecasters/refined` and needs 0.4 to 3.3 seconds for one forecast. An earlier version in `forecasters/combined` takes 0.1 to 0.3 seconds and is slightly less accurate.

## Forecast with a tailored program

The folder `tailored/` holds the programs for each dataset. `forecast` averages the programs of a dataset.

```python
import datetime as dt

sys.path.insert(0, "tailored")
from forecast import forecast

# four weeks of made-up petrol prices, Monday to Sunday, with the weekly cycle of Perth
y = [183.2, 181.0, 203.9, 199.5, 195.1, 191.0, 187.1] * 4
q = forecast(y, H=7, m=7, freq="D", start=dt.datetime(2026, 11, 2),
             source="fifth_collection/fuelwatch", name="6021 BALCATTA 229 Balcatta Rd")
```

`start` is the time of the first forecast step. `name` is the name of the series as listed in `source.json` of the same folder, and `about.md` there describes the source.

The programs in `tailored/long_horizon_history/` also read the earlier values of all series in the dataset. `forecast_with_history` takes the complete series and the time of their first values. It uses only values before `start`, and the programs receive copies of them. Each LLM wrote these programs in two rounds, first with `brief_long_horizon_history.md` and then with `brief_long_horizon_history_revision.md`, after the general program inside had been extended to 8,192 steps.

```python
from forecast import forecast_with_history

# series: {"oil temperature": array, ...}    first: {"oil temperature": dt.datetime(2016, 7, 1), ...}
q = forecast_with_history(series, first, H=720, m=24, freq="H", per_day=24, start=dt.datetime(2017, 10, 24),
                          source="long_horizon_history/ETTh1", name="oil temperature")
```

## Put a tailored program around another model

```python
def my_model(y, H, m, freq):
    """Any forecaster that returns the quantiles 0.1 to 0.9 with shape (9, H)."""
    return predict(y, H, m, freq)

q = forecast(y, H=7, m=7, freq="D", start=dt.datetime(2026, 11, 2), inside=my_model,
             source="fifth_collection/fuelwatch", name="6021 BALCATTA 229 Balcatta Rd")
```

## Write a program for your own data

1. Give `tailored/brief_english.md` to a coding agent, together with a description of your data and its history.
2. Save the program it writes in a new folder, for example `tailored/my_shop/program.py`.
3. Add the file `tailored/my_shop/source.json` with this content. The time zone is that of `start`.

```json
{"index_time_zone": "UTC", "pages": [], "page_of_series": {}}
```

Then `forecast(..., source="my_shop", name="my series")` runs it.

## The almanac

The almanac is a page about one data source. It says how high each month usually is, which days are special, and whether the series follows wall clocks, the tides or the sun. A language model writes it from one or two sentences about the source, and `almanac/almanac.py` puts it around any forecaster. The tailored programs of the recent sources start from the general program with the almanac around it.

```python
import json

sys.path.insert(0, "almanac")
from almanac import forecast as forecast_with_almanac, read_pages

names = json.load(open("almanac/series.json"))["fourth_collection"]
files = [f"almanac/pages/fourth_collection/{i}.json" for i in range(1, 9)]
page = read_pages(files, names)["norway"][names["norway"][0]]  # road traffic in Norway

y = 100 + 20 * np.sin(np.arange(720) * 2 * np.pi / 24)
q = forecast_with_almanac(predict, y, H=168, m=24, freq="H",
                          start=dt.datetime(2026, 12, 20), index_tz="UTC", page=page)
```

To cover a new source, give the brief in `almanac/briefs/` and a description of the source to a language model, and save its answer as one of these JSON files.

## What is in each folder

| Folder | Content |
|---|---|
| `forecasters/` | The general program and two other versions of it, ready to import |
| `tailored/` | The tailored programs, the code that runs them, the descriptions of the sources, and the briefs. `fourth_collection/` and `fifth_collection/` hold the recent sources, `long_horizon/` and `gift_eval/` the older benchmarks, and `long_horizon_history/` the programs that read all earlier values |
| `almanac/` | The code of the almanac, the briefs, and the pages that the language models wrote |
| `corrections/` | Thirteen small programs. Each changes a finished forecast of any model where the history shows evidence of one particular mistake |
| `wrappers/` | A memory for special dates and forecasts for groups of series |
| `programs/` | Every program that we scored on the way to the general program, one folder per condition |
| `briefs/` | The text that each author received, in the original Chinese. `observations.md` holds the eleven observations |
| `data/` | Download scripts for the sources recorded after the knowledge cutoff, and the list of series. Raw data are not included |
| `results/` | Scores by dataset |
| `SHA256SUMS` | Hash of every file |

| File in `results/` | Content |
|---|---|
| `tailored_programs.json` | The tailored programs on all tests, also around other forecasters |
| `distant_horizons_mse.json` | Squared errors of the general program and its earlier versions on the datasets with long horizons |
| `gift_eval_mase_crps.json` | The same on GIFT-Eval, in total and by configuration |
| `gift_eval_dates_and_groups.json` | GIFT-Eval with the wrappers |
| `three_collections_together.json` | The general program and the almanac on 64 recent sources |
| `first_test_after_cutoff.json`, `new_sources_almanac.json`, `repeat_on_ten_sources.json` | These sources one by one, with and without the almanac |
| `new_sources_corrections.json`, `corrections_on_earlier_benchmarks.json` | The corrections on recent sources and on older benchmarks |
| `older_benchmarks_almanac.json` | The almanac on the older benchmarks, as scored first and after correcting one line |
| `effort_and_other_language_models.json` | Programs by four language models and at three levels of reasoning effort |

The programs are the files that we scored, without any later change. There are two differences. In `almanac/almanac.py` we corrected one line after the tests, which failed for series that are zero most of the time. The averages on the recent sources do not change. Those on the older benchmarks do, and `older_benchmarks_almanac.json` lists both runs. `forecasters/refined/forecaster.py` is the scored file `prog.py` with one more line, which handles histories whose last 4,096 values are all missing. Both give the same scores. Some programs sort values that can be equal, and the order in which NumPy returns equal values depends on the CPU. Forecasts can therefore differ slightly between computers. Some comments are in Chinese. In the briefs and the download scripts, local paths were replaced.
