# hospital

767 monthly series of patient counts that belong to medical products and problems in hospitals, January 2000 to December 2006.

单位：不详。时间戳：see the description。
频率 M，建议的季节周期 m = 12。一共 767 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：T1、T11、T20、T30、T40、T49、T59、T69、T79、T88、T98、T108…。

手上的历史：约 2000-01-01 到 2005-12-31（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 12 步：每次给起点以前的历史（最多最近 8192 步），预测 12 步（short）。
