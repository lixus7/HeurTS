# bizitobs_application

Monitoring of a demonstration web shop made of small services, two series for the application, every ten seconds for about a day.

单位：不详。时间戳：see the description。
频率 10S，建议的季节周期 m = 360。一共 2 条序列，`history.pkl` 里放了 2 条：Robot-Shop_dim0、Robot-Shop_dim1。

手上的历史：约 2023-03-13 到 2023-03-14（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 1200 步：每次给起点以前的历史（最多最近 8192 步），预测 60 步（short）、600 步（medium）、900 步（long）。
