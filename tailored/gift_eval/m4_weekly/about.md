# m4_weekly

359 weekly series that have nothing to do with each other. They come from economics, finance, demography, industry and other fields and were collected for a forecasting competition in 2018. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 W-SUN（一周在日结束，start 是那一周的标签），建议的季节周期 m = 1。一共 359 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、5、9、14、18、23、27、32、36、41、45、50…。

手上的历史：约 1749-12-29 到 1793-10-07（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 13 步：每次给起点以前的历史（最多最近 8192 步），预测 13 步（short）。
