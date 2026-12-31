# kdd_cup_2018_with_missing/H

Air quality at 59 stations in Beijing and London, January 2017 to March 2018, with missing values. The 270 series are concentrations of pollutants such as fine particles, nitrogen dioxide, ozone and carbon monoxide.

单位：不详。时间戳：see the description。
频率 H，建议的季节周期 m = 24。一共 270 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：T1、T4、T8、T11、T15、T18、T21、T25、T28、T32、T35、T38…。

手上的历史：约 2017-01-01 到 2018-01-31（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 1440 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
