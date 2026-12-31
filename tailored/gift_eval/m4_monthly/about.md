# m4_monthly

48,000 monthly series that have nothing to do with each other. They come from economics, finance, demography, industry and other fields and were collected for a forecasting competition in 2018. Start dates in the file are not reliable.

单位：不详。时间戳：see the description。
频率 M，建议的季节周期 m = 12。一共 48000 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、608、1215、1823、2430、3038、3645、4253、4861、5468、6076、6683…。

手上的历史：约 1750-01-01 到 1805-05-05（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 18 步：每次给起点以前的历史（最多最近 8192 步），预测 18 步（short）。
