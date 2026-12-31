# hog

Electricity use per hour of buildings of one large institution in Minneapolis, United States. Each series name is the main use of a building.

单位：kWh。时间戳：local time。
频率 H，一天 24 个点。24 条序列，名字是用途加编号：lodging_000、office_001、office_002、office_003、office_004、office_005、public_006、office_007、office_008、education_009、office_010、office_011、office_012、office_013、education_014、office_015、public_016、education_017、education_018、office_019、public_020、education_021、public_022、office_023。

手上的历史：2016-01-01 00:00 到 2016-12-31 11:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2016-12-31 12:00 到 2017-12-02 00:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
