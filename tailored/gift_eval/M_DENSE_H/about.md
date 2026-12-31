# M_DENSE/H

Traffic intensity at 30 measuring points on streets in Madrid, Spain. Forecasts are made by hour and by day.

单位：vehicles per hour。时间戳：local time。
频率 H，建议的季节周期 m = 24。一共 30 条序列，`history.pkl` 里放了 30 条：0、1、2、3、4、5、6、7、8、9、10、11…。

手上的历史：约 2018-01-01 到 2019-10-03（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 2160 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
