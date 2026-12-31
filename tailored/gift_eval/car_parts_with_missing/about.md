# car_parts_with_missing

2,674 monthly series of the sales of car parts, January 1998 to March 2002. Most parts sell rarely, so that many values are zero.

单位：不详。时间戳：see the description。
频率 M，建议的季节周期 m = 12。一共 2674 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：T1、T35、T69、T103、T136、T170、T204、T238、T272、T306、T339、T373…。

手上的历史：约 1998-01-01 到 2001-04-02（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 12 步：每次给起点以前的历史（最多最近 8192 步），预测 12 步（short）。
