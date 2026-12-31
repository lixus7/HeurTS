# bizitobs_l2c/5T

Monitoring of a business process from the first contact with a customer to the payment, seven series.

单位：不详。时间戳：see the description。
频率 5T，建议的季节周期 m = 288。一共 7 条序列，`history.pkl` 里放了 7 条：L2C_dim0、L2C_dim1、L2C_dim2、L2C_dim3、L2C_dim4、L2C_dim5、L2C_dim6。

手上的历史：约 2020-11-01 到 2021-02-07（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 3600 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
