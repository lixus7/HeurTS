# ett2/15T

A second electricity transformer in another county of the same province in China, with the same seven series. Forecasts are made by quarter hour, hour, day and week.

单位：MW or MVar for loads, degrees Celsius for oil temperature。时间戳：local time。
频率 15T，建议的季节周期 m = 96。一共 7 条序列，`history.pkl` 里放了 7 条：high useful load、high useless load、middle useful load、middle useless load、low useful load、low useless load、oil temperature。

手上的历史：约 2016-07-01 到 2018-04-12（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 7200 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
