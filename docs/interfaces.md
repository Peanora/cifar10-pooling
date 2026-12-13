# 共享接口

## 接入关系

- A 维护公共网络、数据、窗口、训练、评估、绘图和汇总。B、C、D 只负责各自的 max、avg、l2 算子、测试和训练。
- 模型输入为 N×3×32×32，输出为 N×10 的分类分数。对照实验除池化方法外，网络结构和可训练参数量一致。相同种子从同一份初始权重独立训练，并重置优化器、样本顺序与增强随机序列。

## 池化约定

使用浮点张量 N×C×H×W、正整数窗口 k 和步长 s，不填充。窗口输出 N×C×H′×W′×k×k，H′ = floor((H−k)/s)+1，W′ 同理。三个池化结果均去掉末两维，保持输入设备、类型和求导能力。默认 k=s=2。窗口大于输入或步长非法时报告 ValueError。

以 [[1,3],[2,9]] 为例，最大值为 9，平均值为 3.75，L2 为 √95。L2 使用平方和开根号，零窗口输出及约定梯度均为 0。参考算子只用于验证。

## 数据与运行记录

- 数据加载器按 train、val、test 返回，每批包含图像、标签、原始编号。固定训练与验证划分，索引标明所属官方数据集。只有训练集使用随机增强。测试集不参与选模。
- 运行目录为 `runs/<pool>/seed_<seed>/`。按验证准确率最高选模，同分取最早一轮。配置、种子、代码版本、划分标识写入 run.json，另存 best.pt 和 last.pt。
- history.csv 训练时自动写入。每轮一行，字段为 epoch, train_loss, train_acc, val_loss, val_acc, seconds。轮次从 1 开始，准确率在 0 到 1 之间，计时含验证。
- predictions.csv 评估时自动写入。字段为 sample_id, true_label, pred_label, confidence。测试样本编号沿用官方测试集位置，类别为 0 到 9。程序在 metrics.json 记录 test_loss、test_acc 和选模轮次。
- outputs/ 下分别存放 curves、metrics 和 features。相同输入算子对照使用同一池化前张量，跨模型比较使用相同样本及层位，不默认相同通道编号具有相同语义。保留原始色标及归一化形态图。

自动打包时只收录五个文件（run.json、history.csv、best.pt、metrics.json、predictions.csv）。根目录下的 max_results.zip、avg_results.zip、l2_results.zip 随各自的算法与测试提交。汇总时临时读取三个包，缺包时拒绝混用旧数据。保留 last.pt 供本机恢复。汇总核对实验模式、公共版本、方法源文件、配置、样本编号、权重和日志，图片以首个种子为例。不同机器的耗时仅供参考。
