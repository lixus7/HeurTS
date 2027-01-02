<div align="center">

<h1>Heuristic Learning for Time Series Forecasting</h1>

<h3>Beating Neural Forecasters with Code and Common Sense</h3>

<p><a href="https://github.com/lixus7/Time-Series-Works-Conferences">Du&nbsp;Yin</a><sup>1</sup>,
<a href="https://yuetan031.github.io/">Yue&nbsp;Tan</a><sup>2</sup>,
<a href="https://forrestxie9.github.io/Lindong_Xie/">Lindong&nbsp;Xie</a><sup>3,1</sup>,
<a href="https://jingdu-cs.github.io/">Jing&nbsp;Du</a><sup>1,4</sup>,
<a href="https://scholar.google.com/citations?user=wDfgGDkAAAAJ">Xiachong&nbsp;Lin</a><sup>1</sup>,
<a href="https://ruiyiyang01.github.io/">Ruiyi&nbsp;Yang</a><sup>1</sup>,
<a href="https://wilsonwongso.dev/">Wilson&nbsp;Wongso</a><sup>1</sup>,
<a href="https://nktoan.github.io/">Toan&nbsp;Nguyen</a><sup>1</sup>,
<a href="https://scholar.google.com/citations?user=NlNF6b0AAAAJ">Xiaobao&nbsp;Song</a><sup>5</sup>,
<a href="https://haoxue01.github.io/">Hao&nbsp;Xue</a><sup>5,1</sup>,
<a href="https://fsalim.github.io/">Flora&nbsp;Salim</a><sup>1</sup></p>

<p><sup>1</sup>University of New South Wales &nbsp;
<sup>2</sup>Griffith University<br>
<sup>3</sup>The Hong Kong Polytechnic University &nbsp;
<sup>4</sup>University of Auckland<br>
<sup>5</sup>Hong Kong University of Science and Technology (Guangzhou)</p>

<p>
<a href="https://arxiv.org/abs/2612.50186"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2612.50186-b31b1b"></a>
<a href="https://lixus7.github.io/HeurTS/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-d95f03"></a>
<a href="docs/guide.md"><img alt="Guide" src="https://img.shields.io/badge/Docs-Guide-367fba"></a>
<a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-858c94"></a>
</p>

<img src="assets/overview.png" width="100%" alt="Overview of HeurTS. Two language models write their knowledge of forecasting down as code once. Afterwards only this code makes the forecasts.">

</div>

**HeurTS lets a large language model write down what it knows about time series as code.** The model reads the past of a dataset and writes a program that forecasts it. The program has no trained weights, and it runs on one CPU core without the language model.

- **HeurTS-General** is a single program for any time series.
- **HeurTS-Tailored** is the average of two programs written for one dataset, one by GPT-6.3 Astra and one by Claude Opus 5.6.

The [paper](https://arxiv.org/abs/2612.50186) describes the method and all experiments. On the [project page](https://lixus7.github.io/HeurTS/), you can replay the forecasts and read the programs.

## Quick start

```bash
git clone https://github.com/lixus7/HeurTS.git
cd HeurTS
pip install -r requirements.txt
```

Forecast any series with the general program.

```python
import numpy as np
from heurts import general

y = 100 + 20 * np.sin(np.arange(720) * 2 * np.pi / 24)  # 30 days of hourly values
q = general(y, H=168, m=24, freq="H")                   # the next week
print(q.shape)                                          # (9, 168), the quantiles 0.1 to 0.9
```

Forecast a source that has its own programs, here the petrol prices of a station in Perth.

```python
import datetime as dt
from heurts import tailored

prices = [183.2, 181.0, 203.9, 199.5, 195.1, 191.0, 187.1] * 4  # four made-up weeks
station = dict(source="fifth_collection/fuelwatch", name="6021 BALCATTA 229 Balcatta Rd")
week = dict(H=7, m=7, freq="D", start=dt.datetime(2026, 11, 2))
q = tailored(prices, **week, **station)
```

Most tailored programs can also correct the forecast of another model. Pass any function that returns nine quantiles.

```python
def my_model(y, H, m, freq):
    return general(y, H, m, freq)  # replace this line with your own model

q = tailored(prices, inside=my_model, **week, **station)
```

## Results

<img src="assets/sources.png" width="100%" alt="Map of the 54 public sources and the average error of HeurTS-Tailored and six pretrained models.">

The table shows the difference in error from Chronos-2, a pretrained model with 119 million parameters. Lower is better.

| Test | Error | HeurTS-General | HeurTS-Tailored |
|---|---|---:|---:|
| Eleven standard datasets, long horizons | MSE | −6.4% | **−33.3%** |
| Seven other datasets, long horizons | MSE | +1.4% | **−10.1%** |
| GIFT-Eval | MASE | +2.3% | **−5.9%** |
| 54 recent public sources | MASE | −1.9% | **−12.8%** |

The language models read the past of each dataset before they wrote its programs, whereas Chronos-2 sees only the history of each forecast. The recent sources were recorded after the knowledge cutoff of both language models. The [guide](docs/guide.md#results) also covers longer histories and stronger models, and the scores of every dataset are in [`results/`](results).

## Example

<img src="assets/subway.png" width="100%" alt="A tailored program for the New York City subway and its forecast for Christmas.">

Claude Opus 5.6 wrote this program for the New York City subway from data up to 31 October, together with an almanac of holidays that GPT-6.3 Astra had written. The program sets Christmas Day to 0.67 times a normal Sunday and forecasts 1.56 million riders, close to the true 1.49 million. Chronos-2 sees only the numbers and expects 4.22 million.

## Write a program for your own data

1. Give [`tailored/brief_english.md`](tailored/brief_english.md) to a coding agent, together with your data and a few sentences about them.
2. Save its program as `tailored/my_shop/program.py`.
3. Add `tailored/my_shop/source.json` with the content `{"index_time_zone": "UTC", "pages": [], "page_of_series": {}}`.

Then call `tailored(..., source="my_shop", name="my series")`.

## Repository

| Folder | Content |
|---|---|
| [`forecasters/`](forecasters) | HeurTS-General |
| [`tailored/`](tailored) | The tailored programs and the briefs for the language models |
| [`almanac/`](almanac) | The almanacs of holidays and seasons, and the code that applies them |
| [`programs/`](programs) | All programs that we scored on the way to HeurTS-General |
| [`briefs/`](briefs) | The original briefs in Chinese, with the eleven observations |
| [`data/`](data) | Download scripts for the recent sources |
| [`results/`](results) | Scores of every dataset |

The [guide](docs/guide.md) explains every folder and shows how to use the almanac and long histories.

## Citation

```bibtex
@misc{yin2026heurts,
  title = {{Heuristic Learning for Time Series Forecasting:
    Beating Neural Forecasters with Code and Common Sense}},
  author = {Yin, Du and Tan, Yue and Xie, Lindong and
    Du, Jing and Lin, Xiachong and Yang, Ruiyi and
    Wongso, Wilson and Nguyen, Toan and Song, Xiaobao and
    Xue, Hao and Salim, Flora},
  year = {2026},
  eprint = {2612.50186},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.50186}
}
```

## License

The code and the texts are under the [MIT License](LICENSE). The data belong to their providers, and the download scripts fetch them from the original sources.
