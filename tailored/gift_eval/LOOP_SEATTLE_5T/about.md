# LOOP_SEATTLE/5T

Average speed of traffic at 323 detector stations on the freeways I-5, I-405, I-90 and SR-520 around Seattle, United States. Forecasts are made by five minutes, hour and day. The series is a speed: it is high when the road is empty and falls in congestion.

单位：miles per hour。时间戳：local time。
频率 5T，建议的季节周期 m = 288。一共 323 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：0、4、8、12、16、20、24、30、34、38、43、47…。

手上的历史：约 2015-01-01 到 2015-11-24（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 10800 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
