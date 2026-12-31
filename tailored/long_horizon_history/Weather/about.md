# Weather

Weather station on the roof of the Max Planck Institute for Biogeochemistry in Jena, Germany (50.91 N 11.57 E). Forecasts are made by ten minutes, hour and day.

单位：as given with each name。时间戳：local standard time, UTC+1 all year。
频率 10T，一天 144 个点。21 条序列：air pressure (mbar)、air temperature (degC)、potential temperature (K)、dew point (degC)、relative humidity (%)、saturation water vapour pressure (mbar)、actual water vapour pressure (mbar)、water vapour pressure deficit (mbar)、specific humidity (g/kg)、water vapour concentration (mmol/mol)、air density (g/m3)、wind speed (m/s)、maximum wind speed (m/s)、wind direction (deg)、rainfall (mm)、duration of rain (s)、short wave downward radiation (W/m2)、photosynthetically active radiation (umol/m2/s)、maximum photosynthetically active radiation (umol/m2/s)、logger temperature (degC)、carbon dioxide (ppm)。

手上的历史：2020-01-01 00:10 到 2020-10-19 18:10（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：2020-10-19 18:20 到 2020-12-31 06:20，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
