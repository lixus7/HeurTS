# jena_weather/D

Weather station on the roof of the Max Planck Institute for Biogeochemistry in Jena, Germany (50.91 N 11.57 E). Forecasts are made by ten minutes, hour and day.

单位：as given with each name。时间戳：local standard time, UTC+1 all year。
频率 D，建议的季节周期 m = 1。一共 21 条序列，`history.pkl` 里放了 21 条：air pressure (mbar)、air temperature (degC)、potential temperature (K)、dew point (degC)、relative humidity (%)、saturation water vapour pressure (mbar)、actual water vapour pressure (mbar)、water vapour pressure deficit (mbar)、specific humidity (g/kg)、water vapour concentration (mmol/mol)、air density (g/m3)、wind speed (m/s)…。

手上的历史：约 2020-01-01 到 2020-11-02（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 60 步：每次给起点以前的历史（最多最近 8192 步），预测 30 步（short）。
