# 四人开发分工与模块交接

### A · 训练与复现

- `cifar_pool/model.py` · 公共 CNN 主干和池化注入。按池化标识构建同结构的十分类网络。
- `cifar_pool/train.py` · 单组训练与恢复。记录每轮训练与验证结果并保存最佳权重、恢复状态。
- `cifar_pool/run_all.py` · 统一实验入口。按配置组织训练、评估与分析，避免不同实验互相覆盖。
- `tests/test_training.py` · 覆盖网络形状、共享初始权重、选模和恢复。另维护 config/experiment.json 与运行说明。

### B · 最大值池化、数据与曲线

- `cifar_pool/pooling/max_pool.py` · 最大值池化。返回各局部窗口内的最大响应。
- `cifar_pool/data.py` · CIFAR-10 数据管线。返回 train、val、test 加载器及可复核的划分索引。
- `cifar_pool/curves.py` · 学习曲线与计时分析。由各次 history.csv 生成四类学习曲线与耗时表。
- `tests/test_data_max.py` · 核对池化、数据划分、读取顺序、曲线与日志。

### C · 平均值池化与分类评估

- `cifar_pool/pooling/avg_pool.py` · 平均值池化。返回各局部窗口内的算术平均值。
- `cifar_pool/evaluate.py` · 独立测试集评估。用选定权重记录测试指标与逐图预测，保留原始样本编号。
- `cifar_pool/metrics.py` · 性能汇总与误分类分析。生成分类指标、重复实验统计、混淆矩阵和案例索引。
- `tests/test_eval_avg.py` · 核对池化、分类计数、均值、标准差和错例索引。

### D · L2 池化与特征可视化

- `cifar_pool/pooling/windows.py` · 共享窗口提取。按约定拆出空间窗口，末两维为窗口的行、列。
- `cifar_pool/pooling/l2_pool.py` · L2 范数池化。对每个窗口求平方和的平方根，处理全零窗口的梯度。
- `cifar_pool/features.py` · 特征提取与可视化。按层名取出池化前后的特征。生成同输入算子对照和已训练模型响应对照。
- `tests/test_features_l2.py` · 核对步长、窗口、梯度、样本编号和可视化输入。
