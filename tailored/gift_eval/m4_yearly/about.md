# m4_yearly

22,974 yearly series that have nothing to do with each other. They come from economics, finance, demography, industry and other fields and were collected for a forecasting competition in 2018. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 A-DEC，建议的季节周期 m = 1。一共 22974 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、291、582、872、1163、1454、1745、2036、2326、2617、2908、3199…。

手上的历史：约 1750-01-01 到 1804-01-04（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 6 步：每次给起点以前的历史（最多最近 8192 步），预测 6 步（short）。
