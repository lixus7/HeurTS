# bizitobs_service

Monitoring of the services of a demonstration web shop, such as its database, two series per service, every ten seconds for about a day.

单位：不详。时间戳：see the description。
频率 10S，建议的季节周期 m = 360。一共 42 条序列，`history.pkl` 里放了 42 条：MySQL@3306 on demo-mysql_dim0、MySQL@3306 on demo-mysql_dim1、cart_dim0、cart_dim1、catalogue-demo_dim0、catalogue-demo_dim1、catalogue_dim0、catalogue_dim1、cities_dim0、cities_dim1、discount_dim0、discount_dim1…。

手上的历史：约 2023-03-13 到 2023-03-14（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 1200 步：每次给起点以前的历史（最多最近 8192 步），预测 60 步（short）、600 步（medium）、900 步（long）。
