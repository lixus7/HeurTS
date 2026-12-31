# gfc17_load

Electricity demand per hour in the eight load zones of the grid operator ISO New England, United States.

单位：MW。时间戳：local time。
频率 H，一天 24 个点。8 条序列：Connecticut、Maine、New Hampshire、Rhode Island、Vermont、Northeast Massachusetts and Boston、Southeast Massachusetts、West and Central Massachusetts。

手上的历史：2016-01-01 00:00 到 2016-12-31 11:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2016-12-31 12:00 到 2017-12-02 00:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
