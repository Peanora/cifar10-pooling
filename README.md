# CIFAR-10 自定义池化对照实验

**当前版本为项目骨架。** Python 文件仅声明接口，调用会明确提示尚未实现。尚无可运行的训练、测试或数据下载流程。

目标是在同一 CNN 中比较最大值、平均值与 L2 范数池化。记录收敛曲线、测试准确率和特征图，分析轮廓、纹理及背景响应的差异。

## 代码归属

| 成员 | 职责 | 模块（相对 cifar_pool/） | 对应测试（相对 tests/） |
| --- | --- | --- | --- |
| A | 训练与复现 | `model.py`、`train.py`、`run_all.py` | `test_training.py` |
| B | 最大值池化、数据与曲线 | `pooling/max_pool.py`、`data.py`、`curves.py` | `test_data_max.py` |
| C | 平均值池化与分类评估 | `pooling/avg_pool.py`、`evaluate.py`、`metrics.py` | `test_eval_avg.py` |
| D | L2 池化与特征可视化 | `pooling/windows.py`、`pooling/l2_pool.py`、`features.py` | `test_features_l2.py` |

- [四人开发分工与模块交接](CONTRIBUTING.md)
- [公共接口、数据流与输出格式](docs/interfaces.md)
- [实验配置草案](config/experiment.json) · [测试约定](tests/README.md)
- [CIFAR-10 数据来源](https://cave.cs.toronto.edu/kriz/cifar.html)

## 本地目录

预定使用 Python 与 PyTorch。仓库根目录下的 data/ 用于原始数据，runs/ 用于训练，outputs/ 用于汇总分析。它们由后续程序按需创建，均已忽略。私有报告和课程原件放在仓库之外。

每种池化暂定使用同一组 3 个种子，共 9 次训练。参数、依赖版本及可执行入口在实现和验证后更新。结果应来自实际运行，配置值不能当作实验结果。
