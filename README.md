# CIFAR-10 池化对比实验

三人各自实现并训练一种池化，公共程序负责数据、CNN、断点恢复、测试、结果打包与汇总。

## 在项目根目录准备环境

使用 Python 3.11 至 3.13。在 Windows PowerShell 中执行以下命令。

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m cifar_pool.run_all --smoke
```

已有本地环境时可直接执行最后一行。首次运行会从 [CIFAR-10 官方来源](https://cave.cs.toronto.edu/kriz/cifar.html) 下载到 data/。默认选择可用 CUDA，否则使用 CPU。安装的 PyTorch 是否支持 CUDA 可通过 `python -c "import torch; print(torch.cuda.is_available())"` 检查。

`--smoke` 使用内置参考算子、真实小样本和两个训练轮次，结果单独放在 smoke/ 中，只用于检查框架。正常运行需完成所选池化，不会自动替换成内置算子。

## 三位同学

查看[一页任务说明](CONTRIBUTING.md)。只需改自己的方法和测试。以最大值为例，重复最后一条命令可从已完成的轮次继续，配置或算子变化时应先另存原有结果目录。

```powershell
.\.venv\Scripts\python.exe -m cifar_pool.run_all --check max
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool max
```

## 负责人汇总

收齐三位同学的源码和测试，放回原位置。将三个可信的结果包直接解压到项目根目录，检查 runs/max、runs/avg、runs/l2 均有三个种子目录，避免多套一层目录。保留已有结果，勿直接覆盖。执行以下命令。

```powershell
.\.venv\Scripts\python.exe -m cifar_pool.run_all --summary
```

查看 outputs/metrics/summary.csv、outputs/curves/curves.png、outputs/metrics/confusion.png 及 outputs/features/。详细规则见[公共接口说明](docs/interfaces.md)。
