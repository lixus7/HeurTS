# spain

Electricity demand of the whole of Spain per hour.

单位：MW。时间戳：central European standard time, UTC+1 all year。
频率 H，一天 24 个点。1 条序列：Spain。

手上的历史：2016-09-19 16:00 到 2017-11-10 07:00（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2017-11-10 08:00 到 2018-12-02 00:00，在这段里每隔一段取一个起点，**每次只给起点以前最近的 720 步**，预测后面 720 步。
