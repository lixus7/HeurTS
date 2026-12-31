# hierarchical_sales/W

Packs sold per day of 118 pasta products from four brands in one grocery store in Italy. Forecasts are made by day and by week.

单位：packs。时间戳：local calendar days。
频率 W-WED（一周在三结束，start 是那一周的标签），建议的季节周期 m = 1。一共 118 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：QTY_B1_1、QTY_B1_2、QTY_B1_4、QTY_B1_5、QTY_B1_7、QTY_B1_8、QTY_B1_10、QTY_B1_11、QTY_B1_13、QTY_B1_14、QTY_B1_16、QTY_B1_17…。

手上的历史：约 2014-01-08 到 2018-05-23（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 32 步：每次给起点以前的历史（最多最近 8192 步），预测 8 步（short）。
