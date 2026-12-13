# 公共框架测试

在已安装依赖的项目环境中执行 `python -m unittest discover -s tests -v`。test_training.py 用构造的小样本检查窗口、样本顺序、模型初值、中断恢复和汇总校验，无需联网。

test_data_max.py、test_eval_avg.py、test_features_l2.py 是三位同学的测试位置。公共测试通过不表示三个算子已经实现。
