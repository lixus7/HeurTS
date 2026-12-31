# bitbrains_rnd/5T

Load of 500 virtual machines for research, development and management in a data centre that runs business software for companies, two series per machine, summer 2013.

单位：不详。时间戳：see the description。
频率 5T，建议的季节周期 m = 288。一共 1000 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：rnd_142_dim0、rnd_18_dim1、rnd_191_dim1、rnd_391_dim0、rnd_311_dim1、rnd_159_dim1、rnd_303_dim0、rnd_487_dim1、rnd_491_dim1、rnd_163_dim0、rnd_450_dim0、rnd_194_dim1…。

手上的历史：约 2013-06-30 到 2013-07-25（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 1440 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
