# electricity/15T

Electricity use of 370 clients in Portugal, such as homes, shops, offices and factories, metered every 15 minutes. Forecasts are made for each client by quarter hour, hour, day and week.

单位：kW or kWh。时间戳：local time of Portugal。
频率 15T，建议的季节周期 m = 96。一共 370 条序列，`history.pkl` 里放了 80 条（隔着取的样本，考试考全部序列）：MT_001、MT_006、MT_010、MT_015、MT_020、MT_024、MT_029、MT_034、MT_038、MT_043、MT_048、MT_052…。

手上的历史：约 2011-01-01 到 2014-08-04（`series` 是名字到数组，`first` 是每条第一个点的时间）。
考试紧接在后面，一共 14400 步：每次给起点以前的历史（最多最近 8192 步），预测 48 步（short）、480 步（medium）、720 步（long）。
