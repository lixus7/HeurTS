# temperature_rain_with_missing

32,072 daily series of temperature observations and rain forecasts for 422 weather stations across Australia, May 2015 to April 2017, with missing values.

单位：不详。时间戳：see the description。
频率 D，建议的季节周期 m = 1。一共 32072 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：T0、T406、T812、T1218、T1624、T2030、T2436、T2842、T3248、T3654、T4060、T4466…。

手上的历史：约 2015-05-02 到 2017-01-26（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 90 步：每次给起点以前的历史（最多最近 8192 步），预测 30 步（short）。
