# m4_daily

4,227 daily series that have nothing to do with each other. They come from economics, finance, demography, industry and other fields and were collected for a forecasting competition in 2018. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 D，建议的季节周期 m = 1。一共 4227 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、53、107、160、214、267、321、374、428、481、535、588…。

手上的历史：约 1750-01-01 到 1771-06-22（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 14 步：每次给起点以前的历史（最多最近 8192 步），预测 14 步（short）。
