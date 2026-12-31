# M_DENSE/D

Traffic intensity at 30 measuring points on streets in Madrid, Spain. Forecasts are made by hour and by day.

单位：vehicles per hour。时间戳：local time。
频率 D，建议的季节周期 m = 1。一共 30 条序列，`history.pkl` 里放了 30 条：0、1、2、3、4、5、6、7、8、9、10、11…。

手上的历史：约 2018-01-01 到 2019-10-03（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 90 步：每次给起点以前的历史（最多最近 8192 步），预测 30 步（short）。
