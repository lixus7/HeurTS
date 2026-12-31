# SZ_TAXI/15T

Average speed of taxis on 156 major roads in Luohu District, Shenzhen, China. The series is a speed: it is high when the road is empty and falls in congestion. Forecasts are made by quarter hour and hour.

单位：kilometres per hour。时间戳：local time。
频率 15T，建议的季节周期 m = 96。一共 156 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：90217、90219、90221、90223、90225、92231、92241、92689、92691、92693、92695、92697…。

手上的历史：约 2015-01-01 到 2015-01-24（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 720 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
