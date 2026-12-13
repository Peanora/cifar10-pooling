# 三位同学各负责一种池化

按 [README](README.md) 安装依赖，在项目根目录操作。每个人只修改自己的算法文件和测试文件。

| 人员 | 方法 | cifar_pool/pooling/ 下的算法 | tests/ 下的测试 | 结果包 |
| --- | --- | --- | --- | --- |
| B | 最大值 max | max_pool.py | test_data_max.py | max_results.zip |
| C | 平均值 avg | avg_pool.py | test_eval_avg.py | avg_results.zip |
| D | L2 范数 l2 | l2_pool.py | test_features_l2.py | l2_results.zip |

1. 函数已取得窗口张量，形状为 [批量, 通道, 输出高, 输出宽, 窗口高, 窗口宽]。只对最后两维做运算并返回结果。使用基础张量操作自定义实现。
2. 给自己写手算和边界测试。输入 [[1,3],[2,9]] 的结果分别是 9、3.75、√95。L2 在全零窗口也要保持梯度有限且为 0。
3. 运行 `python -m unittest discover -s tests -p "自己的测试文件名" -v`，确保实际执行了测试。再运行 `python -m cifar_pool.run_all --pool max`，C 用 avg，D 用 l2。命令中的 python 使用项目虚拟环境。
4. 交算法文件、测试文件、自动生成的结果包，以及一小段分析（准确率、一个正确案例和一个错例）。不要改公共参数或上传数据集。
