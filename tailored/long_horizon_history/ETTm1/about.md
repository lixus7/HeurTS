# ETTm1

An electricity transformer in a county of a province in China: loads on the high, middle and low voltage side, each as useful and useless (reactive) load, and the temperature of the oil in the transformer. Loads can be negative. Forecasts are made by quarter hour, hour, day and week.

单位：MW or MVar for loads, degrees Celsius for oil temperature。时间戳：local time。
频率 15T，一天 96 个点。7 条序列：high useful load、high useless load、middle useful load、middle useless load、low useful load、low useless load、oil temperature。

手上的历史：2016-07-01 00:00 到 2017-10-23 23:45（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2017-10-24 00:00 到 2018-02-20 00:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
