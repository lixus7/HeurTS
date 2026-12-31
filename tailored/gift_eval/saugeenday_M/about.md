# saugeenday/M

Mean daily flow of the Saugeen River at Walkerton, Ontario, Canada. Forecasts are made by day and by week.

单位：cubic metres per second。时间戳：local calendar days。
频率 M，建议的季节周期 m = 12。一共 1 条序列，`history.pkl` 里放了 1 条：flow。

手上的历史：约 1915-01-01 到 1973-01-02（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 84 步：每次给起点以前的历史（最多最近 8192 步），预测 12 步（short）。
