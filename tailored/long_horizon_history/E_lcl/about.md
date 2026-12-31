# lcl

Electricity use per hour of single homes in London, United Kingdom, from smart meters.

单位：kWh。时间戳：local time。
频率 H，一天 24 个点。24 条序列，名字是用途加编号：homes_000、homes_001、homes_002、homes_003、homes_004、homes_005、homes_006、homes_007、homes_008、homes_009、homes_010、homes_011、homes_012、homes_013、homes_014、homes_015、homes_016、homes_017、homes_018、homes_019、homes_020、homes_021、homes_022、homes_023。

手上的历史：2012-05-31 11:00 到 2013-03-17 04:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2013-03-17 05:00 到 2013-12-02 00:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
