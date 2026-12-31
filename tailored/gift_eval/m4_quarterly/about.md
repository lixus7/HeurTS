# m4_quarterly

24,000 quarterly series that have nothing to do with each other. They come from economics, finance, demography, industry and other fields and were collected for a forecasting competition in 2018. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 Q-DEC，建议的季节周期 m = 4。一共 24000 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、304、608、911、1215、1519、1823、2126、2430、2734、3038、3342…。

手上的历史：约 1750-01-01 到 1795-04-03（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 8 步：每次给起点以前的历史（最多最近 8192 步），预测 8 步（short）。
