# CIFAR-10 三个训练任务

只做自己的一项。每份 PDF 都可单独使用，下面的命令可以直接复制到 Windows PowerShell 中。

[任务 1 · 最大值池化](docs/tasks/max.pdf) · [任务 2 · 平均值池化](docs/tasks/avg.pdf) · [任务 3 · L2 范数池化](docs/tasks/l2.pdf) · [合订版](docs/tasks/all.pdf)

先安装 Git 和 Python 3.11 至 3.13。第一次使用时逐行执行下列命令。已有仓库时，在含 `requirements.txt` 的项目根目录执行 `git pull --ff-only origin main`，跳过前两行。已装好依赖的同学可以直接进入自己的任务。

```powershell
git clone https://github.com/Peanora/cifar10-pooling.git
Set-Location cifar10-pooling
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**训练和上传规则**　程序会检查算法、下载 CIFAR-10，再按 42、123、2026 三个种子各训练 50 轮。中断后重新执行同一条训练命令即可续训。不要修改公共配置。仓库公开，需要 `main` 写入权限。上传时只选中自己的算法、测试和正式结果包，遇错先停。

## 任务 1　最大值池化

**写算法**　打开 [cifar_pool/pooling/max_pool.py](cifar_pool/pooling/max_pool.py#L5)，找到第 5 行的 `max_pool`。保留前 7 行，包括 `windows = extract_windows(...)`。把第 8 行 TODO 和第 9 行 `raise NotImplementedError` 替换为自己的计算和 `return`，缩进与第 7 行一致。

把每个窗口的最后两维展平，沿最后一维取最大值。只返回数值张量。若最大值并列，选按行展开后的第一个。 使用基础张量运算实现。默认 2×2 窗口、步长 2 时，输入 `[8,32,32,32]` 应输出 `[8,32,16,16]`。

**写测试**　打开 [tests/test_data_max.py](tests/test_data_max.py)，保留第一行说明，从第 2 行开始写。导入以下模块，创建一个继承 `unittest.TestCase` 的类，至少写两个以 `test_` 开头的方法。

```python
import unittest
import torch
from cifar_pool.pooling.max_pool import max_pool
```

- 调用 `max_pool(torch.tensor([[[[1., 3.], [2., 9.]]]]))`，检查输出形状为 `[1,1,1,1]`，数值约为 9。
- 全负数窗口 `[[-4,-2],[-8,-3]]` 应输出 `-2`。上游梯度为 1 时，只有最大值位置的梯度为 1。
- 再测全零窗口。检查梯度时，为输入设置 `requires_grad=True`，执行 `output.sum().backward()`，检查输入的 `.grad`。

**先测试，再训练**　在项目根目录执行第一行，确认至少运行了两个测试并显示 `OK` 后再执行第二行。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_data_max.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool max
```

**提交三个文件**　第一组日志在 `runs/max/seed_42/history.csv`，另两组在同级的 `seed_123` 和 `seed_2026` 目录。等项目根目录出现 `max_results.zip`，逐行执行下列命令。推送后到仓库首页确认能看到该结果包。

```powershell
git add -- cifar_pool/pooling/max_pool.py tests/test_data_max.py
git add -- max_results.zip
git commit -m "完成最大值池化、测试和训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```

## 任务 2　平均值池化

**写算法**　打开 [cifar_pool/pooling/avg_pool.py](cifar_pool/pooling/avg_pool.py#L5)，找到第 5 行的 `avg_pool`。保留前 7 行，包括 `windows = extract_windows(...)`。把第 8 行 TODO 和第 9 行 `raise NotImplementedError` 替换为自己的计算和 `return`，缩进与第 7 行一致。

沿窗口最后两维取均值，或把元素之和除以 `kernel_size ** 2`。除数要随窗口大小变化。 使用基础张量运算实现。默认 2×2 窗口、步长 2 时，输入 `[8,32,32,32]` 应输出 `[8,32,16,16]`。

**写测试**　打开 [tests/test_eval_avg.py](tests/test_eval_avg.py)，保留第一行说明，从第 2 行开始写。导入以下模块，创建一个继承 `unittest.TestCase` 的类，至少写两个以 `test_` 开头的方法。

```python
import unittest
import torch
from cifar_pool.pooling.avg_pool import avg_pool
```

- 调用 `avg_pool(torch.tensor([[[[1., 3.], [2., 9.]]]]))`，检查输出形状为 `[1,1,1,1]`，数值约为 3.75。
- 用全为 5 的 3×3 窗口，传入 `kernel_size=3`，应输出 `5`。2×2 窗口上游梯度为 1 时，四个输入梯度均为 `0.25`。
- 再测全零窗口。检查梯度时，为输入设置 `requires_grad=True`，执行 `output.sum().backward()`，检查输入的 `.grad`。

**先测试，再训练**　在项目根目录执行第一行，确认至少运行了两个测试并显示 `OK` 后再执行第二行。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_eval_avg.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool avg
```

**提交三个文件**　第一组日志在 `runs/avg/seed_42/history.csv`，另两组在同级的 `seed_123` 和 `seed_2026` 目录。等项目根目录出现 `avg_results.zip`，逐行执行下列命令。推送后到仓库首页确认能看到该结果包。

```powershell
git add -- cifar_pool/pooling/avg_pool.py tests/test_eval_avg.py
git add -- avg_results.zip
git commit -m "完成平均值池化、测试和训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```

## 任务 3　L2 范数池化

**写算法**　打开 [cifar_pool/pooling/l2_pool.py](cifar_pool/pooling/l2_pool.py#L5)，找到第 5 行的 `l2_pool`。保留前 7 行，包括 `windows = extract_windows(...)`。把第 8 行 TODO 和第 9 行 `raise NotImplementedError` 替换为自己的计算和 `return`，缩进与第 7 行一致。

将窗口元素逐项平方，沿最后两维求和，再开平方。平方和为 0 时，可先临时替换成 1，开根后再将这些位置的输出置 0，避免反向传播出现无效值。 使用基础张量运算实现。默认 2×2 窗口、步长 2 时，输入 `[8,32,32,32]` 应输出 `[8,32,16,16]`。

**写测试**　打开 [tests/test_features_l2.py](tests/test_features_l2.py)，保留第一行说明，从第 2 行开始写。导入以下模块，创建一个继承 `unittest.TestCase` 的类，至少写两个以 `test_` 开头的方法。

```python
import unittest
import torch
from cifar_pool.pooling.l2_pool import l2_pool
```

- 调用 `l2_pool(torch.tensor([[[[1., 3.], [2., 9.]]]]))`，检查输出形状为 `[1,1,1,1]`，数值约为 √95 ≈ 9.7468。
- 窗口 `[[-3,4],[0,0]]` 应输出 `5`。全零窗口反向传播后的梯度应全为 0，不能出现 NaN 或无穷大。
- 再测全零窗口。检查梯度时，为输入设置 `requires_grad=True`，执行 `output.sum().backward()`，检查输入的 `.grad`。

**先测试，再训练**　在项目根目录执行第一行，确认至少运行了两个测试并显示 `OK` 后再执行第二行。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_features_l2.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool l2
```

**提交三个文件**　第一组日志在 `runs/l2/seed_42/history.csv`，另两组在同级的 `seed_123` 和 `seed_2026` 目录。等项目根目录出现 `l2_results.zip`，逐行执行下列命令。推送后到仓库首页确认能看到该结果包。

```powershell
git add -- cifar_pool/pooling/l2_pool.py tests/test_features_l2.py
git add -- l2_results.zip
git commit -m "完成L2 范数池化、测试和训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```
