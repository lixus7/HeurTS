# azure_vm_traces_2017

Load of virtual machines in a public cloud, average CPU use of 24 machines every five minutes. The dates are not known and the clock starts at an arbitrary time.

单位：percent of the CPU。时间戳：clock starts at an arbitrary time。
频率 5T，一天 288 个点。24 条序列：machine_00、machine_01、machine_02、machine_03、machine_04、machine_05、machine_06、machine_07、machine_08、machine_09、machine_10、machine_11、machine_12、machine_13、machine_14、machine_15、machine_16、machine_17、machine_18、machine_19、machine_20、machine_21、machine_22、machine_23。

手上的历史：第 0 步 到 第 4031 步（`history.pkl`，`series` 是名字到数组，`first` 是第一个点的时间，单位没有动过）。
考试的起点：第 4032 步 到 第 7344 步，在这段里每隔一段取一个起点，每次给起点以前最近的 720 步，和到起点当天零点为止的全部历史，预测后面 720 步。
