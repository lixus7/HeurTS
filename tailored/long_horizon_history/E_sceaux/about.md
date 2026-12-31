# sceaux

Electricity use per hour of one house in Sceaux, a suburb of Paris, France. Electric water heater and air conditioner are among the appliances.

单位：kW。时间戳：local time。
频率 H，一天 24 个点。1 条序列：house。

手上的历史：2008-08-15 15:00 到 2009-10-06 06:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2009-10-06 07:00 到 2010-10-27 23:00，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
