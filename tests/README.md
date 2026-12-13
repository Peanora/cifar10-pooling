# 测试约定

当前只预留测试文件，不包含已通过的测试。实现后使用 Python 的 unittest，测试用构造的小样本，不默认下载数据或启动训练。

- A · `test_training.py` · 训练与复现
- B · `test_data_max.py` · 最大值池化、数据与曲线
- C · `test_eval_avg.py` · 平均值池化与分类评估
- D · `test_features_l2.py` · L2 池化与特征可视化

从项目根目录运行 `python -m unittest discover -s tests -v`。若显示 0 项，表示用例尚未实现，不代表验收通过。

池化测试至少覆盖手算窗口、随机非重复输入与参考算子的输出及梯度、全零输入和两种步长。最大值并列时单独说明梯度规则。
