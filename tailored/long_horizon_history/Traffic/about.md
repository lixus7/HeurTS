# Traffic

Road occupancy per hour at 862 sensors on freeways in the San Francisco Bay Area, United States. The series gives the share of time that a sensor is covered by vehicles, so that it is high in dense traffic.

单位：share between 0 and 1。时间戳：local time。
频率 H，一天 24 个点。862 条序列，名字是用途加编号：sensors_000、sensors_001、sensors_002、sensors_003、sensors_004、sensors_005、sensors_006、sensors_007、sensors_008、sensors_009、sensors_010、sensors_011、sensors_012、sensors_013、sensors_014、sensors_015、sensors_016、sensors_017、sensors_018、sensors_019、sensors_020、sensors_021、sensors_022、sensors_023…。

手上的历史：2015-01-01 00:00 到 2016-08-07 19:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2016-08-07 20:00 到 2016-12-27 12:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
