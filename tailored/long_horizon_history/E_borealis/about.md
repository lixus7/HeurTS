# borealis

Electricity use per hour of single homes in Waterloo, Ontario, Canada.

单位：kW。时间戳：local time。
频率 H，一天 24 个点。8 条序列，名字是用途加编号：homes_000、homes_001、homes_002、homes_003、homes_004、homes_005、homes_006、homes_007。

手上的历史：2011-02-11 16:00 到 2011-06-07 08:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2011-06-07 09:00 到 2011-09-01 03:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
