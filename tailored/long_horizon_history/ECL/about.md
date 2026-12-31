# ECL

Electricity use of 370 clients in Portugal, such as homes, shops, offices and factories, metered every 15 minutes. Forecasts are made for each client by quarter hour, hour, day and week.

单位：kW or kWh。时间戳：local time of Portugal。
频率 H，一天 24 个点。321 条序列，名字是用途加编号：clients_000、clients_001、clients_002、clients_003、clients_004、clients_005、clients_006、clients_007、clients_008、clients_009、clients_010、clients_011、clients_012、clients_013、clients_014、clients_015、clients_016、clients_017、clients_018、clients_019、clients_020、clients_021、clients_022、clients_023…。

手上的历史：2012-01-01 00:00 到 2014-05-26 19:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2014-05-26 20:00 到 2014-12-27 10:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
