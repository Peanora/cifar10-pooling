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

查看[三个训练任务和上传命令](CONTRIBUTING.md)。只需改自己的方法和测试。以最大值为例，重复最后一条命令可从已完成的轮次继续，配置或算子变化时应先另存原有结果目录。

```powershell
.\.venv\Scripts\python.exe -m cifar_pool.run_all --check max
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool max
```

## 负责人汇总

三位同学各自将算法、测试和正式结果包推到 main 后，在项目根目录执行下面两行。程序会从三个结果包读取九组记录，无需手动解压或重新训练。只使用可信组员提供的代码和权重。

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m cifar_pool.run_all --summary
```

查看 outputs/metrics/summary.csv、outputs/curves/curves.png、outputs/metrics/confusion.png 及 outputs/features/。详细规则见[公共接口说明](docs/interfaces.md)。
