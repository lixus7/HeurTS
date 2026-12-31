# covid_deaths

Total number of deaths from COVID-19 up to each day, for 266 countries and regions, 22 January to 20 August 2020. The series are cumulative.

单位：不详。时间戳：see the description。
频率 D，建议的季节周期 m = 1。一共 266 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：T1、T4、T8、T11、T14、T18、T21、T24、T28、T31、T35、T38…。

手上的历史：约 2020-01-22 到 2020-07-22（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 30 步：每次给起点以前的历史（最多最近 8192 步），预测 30 步（short）。
