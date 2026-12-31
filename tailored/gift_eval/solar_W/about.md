# solar/W

Output of 137 solar power plants in the state of Alabama, United States. Forecasts are made for each plant by ten minutes, hour, day and week.

单位：MW。时间戳：local standard time, UTC-6。
频率 W-FRI（一周在五结束，start 是那一周的标签），建议的季节周期 m = 1。一共 137 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：item_0、item_2、item_3、item_5、item_7、item_9、item_10、item_12、item_14、item_15、item_17、item_19…。

手上的历史：约 2006-01-06 到 2006-11-10（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 8 步：每次给起点以前的历史（最多最近 8192 步），预测 8 步（short）。
