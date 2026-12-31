# m4_hourly

414 hourly series that were collected for a forecasting competition in 2018, for example of electricity use and of traffic. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 H，建议的季节周期 m = 24。一共 414 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、5、10、16、21、26、31、37、42、47、52、58…。

手上的历史：约 1750-01-01 到 1750-02-10（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 48 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）。
