# ett1/W

An electricity transformer in a county of a province in China: loads on the high, middle and low voltage side, each as useful and useless (reactive) load, and the temperature of the oil in the transformer. Loads can be negative. Forecasts are made by quarter hour, hour, day and week.

单位：MW or MVar for loads, degrees Celsius for oil temperature。时间戳：local time。
频率 W-THU（一周在四结束，start 是那一周的标签），建议的季节周期 m = 1。一共 7 条序列，`history.pkl` 里放了 7 条：high useful load、high useless load、middle useful load、middle useless load、low useful load、low useless load、oil temperature。

手上的历史：约 2016-07-07 到 2018-03-08（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 16 步：每次给起点以前的历史（最多最近 8192 步），预测 8 步（short）。
