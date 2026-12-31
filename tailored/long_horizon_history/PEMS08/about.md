# PEMS08

Traffic flow every five minutes at 170 stations on freeways in Caltrans District 8, San Bernardino and Riverside, California.

单位：vehicles in five minutes。时间戳：local time。
频率 5T，一天 288 个点。170 条序列，名字是用途加编号：stations_000、stations_001、stations_002、stations_003、stations_004、stations_005、stations_006、stations_007、stations_008、stations_009、stations_010、stations_011、stations_012、stations_013、stations_014、stations_015、stations_016、stations_017、stations_018、stations_019、stations_020、stations_021、stations_022、stations_023…。

手上的历史：2016-07-01 00:00 到 2016-08-19 14:15（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2016-08-19 14:20 到 2016-08-31 12:10，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
