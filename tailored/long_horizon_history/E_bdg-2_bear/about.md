# bdg-2_bear

Electricity use per hour of buildings on the campus of the University of California in Berkeley, United States. Each series name is the main use of a building.

单位：kWh。时间戳：local time。
频率 H，一天 24 个点。24 条序列，名字是用途加编号：education_000、education_001、science_002、lodging_003、education_004、education_005、education_006、education_007、education_008、education_009、lodging_010、education_011、education_012、education_013、education_014、education_015、science_016、public_017、assembly_018、education_019、education_020、education_021、education_022、education_023。

手上的历史：2016-01-01 00:00 到 2016-12-31 11:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2016-12-31 12:00 到 2017-12-02 00:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
