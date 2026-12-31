# restaurant

Number of visitors per day at 807 restaurants in Japan.

单位：visitors。时间戳：local calendar days。
频率 D，建议的季节周期 m = 1。一共 807 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：air_ba937bf13d40fb24、air_9ae7081cb77dc51e、air_d0e8a085d8dc83aa、air_7ef9a5ea5c8fe39f、air_d00161e19f08290b、air_f690c42545146e0a、air_a24bf50c3e90d583、air_b23d0f519291247d、air_7f9e15afafcf4c75、air_947eb2cae4f3e8f2、air_cf5ab75a0afb8af9、air_ca6ae8d49a2f1eaf…。

手上的历史：约 2016-01-01 到 2017-03-24（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 30 步：每次给起点以前的历史（最多最近 8192 步），预测 30 步（short）。
