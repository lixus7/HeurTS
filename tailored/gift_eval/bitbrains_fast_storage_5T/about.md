# bitbrains_fast_storage/5T

Load of 1,250 virtual machines in a data centre that runs business software for companies such as banks, two series per machine, one month in 2013.

单位：不详。时间戳：see the description。
频率 5T，建议的季节周期 m = 288。一共 2500 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：fastStorage_860_dim0、fastStorage_263_dim0、fastStorage_191_dim1、fastStorage_645_dim1、fastStorage_71_dim1、fastStorage_851_dim0、fastStorage_340_dim0、fastStorage_999_dim1、fastStorage_1142_dim1、fastStorage_1049_dim1、fastStorage_185_dim0、fastStorage_765_dim0…。

手上的历史：约 2013-08-12 到 2013-09-06（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 1440 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
