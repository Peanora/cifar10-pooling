# CIFAR-10 三个训练任务

每人选一项。只改自己的算法文件和测试文件，其他设置保持一致。仓库公开，直接推送需要 main 分支写入权限。

在 Windows PowerShell 里从下方命令开始。已克隆的同学在项目根目录运行 `git pull --ff-only origin main` 即可，不用重复克隆。建议使用 Python 3.11 至 3.13。

```powershell
git clone https://github.com/Peanora/cifar10-pooling.git
Set-Location cifar10-pooling
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

算法在 `cifar_pool/pooling/`，测试在 `tests/`。在对应函数中用基础张量运算处理 `windows` 的最后两维，用 `return` 替换未实现提示。给自己的测试文件加上手算样例和全零窗口测试。

## 任务 1　最大值池化

修改 `max_pool.py` 和 `test_data_max.py`。每个窗口取最大值。输入 `[[1,3],[2,9]]` 应得到 9。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_data_max.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool max
```

确认测试实际执行并通过。训练结束看到 `max_results.zip` 后，在项目根目录逐行运行，遇到报错先停下。

```powershell
git add -- cifar_pool/pooling/max_pool.py tests/test_data_max.py max_results.zip
git commit -m "完成最大值池化及训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```

## 任务 2　平均值池化

修改 `avg_pool.py` 和 `test_eval_avg.py`。每个窗口求算术平均值。输入 `[[1,3],[2,9]]` 应得到 3.75。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_eval_avg.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool avg
```

确认测试实际执行并通过。训练结束看到 `avg_results.zip` 后，在项目根目录逐行运行，遇到报错先停下。

```powershell
git add -- cifar_pool/pooling/avg_pool.py tests/test_eval_avg.py avg_results.zip
git commit -m "完成平均值池化及训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```

## 任务 3　L2 范数池化

修改 `l2_pool.py` 和 `test_features_l2.py`。每个窗口的数先平方，再相加、开平方。全零窗口的梯度也应为 0。输入 `[[1,3],[2,9]]` 应得到 √95。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_features_l2.py" -v
.\.venv\Scripts\python.exe -m cifar_pool.run_all --pool l2
```

确认测试实际执行并通过。训练结束看到 `l2_results.zip` 后，在项目根目录逐行运行，遇到报错先停下。

```powershell
git add -- cifar_pool/pooling/l2_pool.py tests/test_features_l2.py l2_results.zip
git commit -m "完成L2 范数池化及训练结果"
git pull --no-rebase --no-edit origin main
git push origin main
```

每条训练命令会先检查算子并自动准备数据，然后独立训练 3 次，每次 50 轮。中断后重新执行同一条命令即可续训。结果包包含最佳权重、日志与评估数据，不用手动压缩。不要提交数据集、试跑包或个人报告。
