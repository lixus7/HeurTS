# Write a forecasting program for one data source

This is a translation of `brief.md`, the Chinese text that our language models received. In our tests the folder of a source also held `SOURCE.md` with its description, `history.pkl` with all histories, and `bt.py`, a script that replays earlier weeks. A coding agent can write such a script itself. Change the dates to your own.

In front of you is a real data source. The description says what it is and which series it has. The histories hold every series up to 31 October 2026. Write a program that serves this source only. From 1 November to 20 December 2026 it receives, once a week, the whole history that is available at that time, and forecasts the next seven days. The program is locked once you finish. The same program serves all eight weeks.

```python
def predict(y, H, m, freq, start, name):
    # y: array, the history of this series up to the start, may contain nan    H: number of steps
    # m: suggested season length in steps    freq: sampling interval
    # start: time of the first step (datetime without a time zone)    name: name of the series
    # returns a numpy array (9, H) with the quantiles 0.1 to 0.9, without nan and in increasing order
```

## Starting point

`base.py` holds a general program that is already accurate, `base.base(y, H, m, freq, start, name)`, with the almanac of this source around it. Seasons, holidays and clock changes have been handled once. `base.refined(y, H, m, freq)` is the general program alone. Your program should be more accurate than `base.base`. The easiest way is to call it first and then change its result or its input. Different series and different steps may use different methods.

## You have three things

1. The history of this source. Look closely at each series. Does it have an upper or lower limit, a grid of values, outages, steps? How similar are the series to each other, how much does the weekend differ, and is something changing recently?
2. Your common sense about this source. What does it measure, what drives it, how will it change in November and December, and what can a general program not know?
3. The replay. It goes back a few weeks in the history before the end of October, forecasts seven days each time, and compares with `base`. First see where `base` is wrong and then think about what to change.

## Reminders

* The replay has few tasks, and a gain within 1% is mostly luck. Keep only changes that have a good reason and that make no starting time worse. If you find none, hand in `base`.
* The test is November and December, not October. Do not fix the level or the ratios of October in the code, and let the program compute them from the history it receives.
* Return to `base` when your change fails.

## Scoring

Two errors count for each series and week, the MASE of the median and the CRPS of the nine quantiles. The errors of the source are added up and compared with those of `base`. Both are equally important.

## Rules

* Import only numpy, scipy, math, datetime, zoneinfo, functools, itertools and base. One call takes at most five seconds.
* Do not read files outside this folder, use the network or call another model. Do not recall or write any real value after 1 November 2026.
* Also hand in a report of half a page that says what you saw, what you changed, and why you believe that it holds in December.
