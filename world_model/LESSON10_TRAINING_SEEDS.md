# 第十课补充：训练初始化的稳定性

本轮只问：固定数据和训练流程后，改变随机初始化，narrow与expanded的离线差异方向是否重复出现？不把它叫作新场景泛化测试。

## 预先固定的实验

- 训练seed：0、1、2；两组每个seed均保留，禁止挑最好的seed。
- seed0使用已有检查点；新增seed1/2各训练narrow、expanded，共4次新训练。
- 数据仍各438条训练，共同205条验证；按原域25、新域180，以及新增低速强制动子集44条分别比较。
- 同样的6→32→32→6网络、300次full-batch更新、Adam、学习率0.001、CPU。X/Y统计量仍只从各自训练集计算。
- 每次训练仍按自己的标准化验证损失选检查点。跨模型比较用物理误差，不直接比较标准化loss。

这套网络没有Dropout，训练也没有mini-batch乱序，所以seed主要改变网络初始化。固定seed给两组相同的原始权重初始化，并不意味着归一化前的物理预测函数相同，因为两组scaler不同。

## 命令与结果

```powershell
.\.venv\Scripts\python.exe -B world_model\step10_training_seeds.py --stage prepare
.\.venv\Scripts\python.exe -B world_model\step10_training_seeds.py --stage run
.\.venv\Scripts\python.exe -B world_model\step10_training_seeds.py --stage inspect
```

prepare在训练前记录数据、旧模型和实现哈希；run拒绝重复启动，使用新目录保存新增模型，旧模型保持原样。实际已运行后，只执行inspect即可查看，无需重复训练。

输出位于artifacts/step10/training_seeds：protocol.json、logs/、models/、predictions.csv、per_seed.csv、across_seeds.csv、metrics.json。日志保存每次训练完整输出。

先读per_seed：每一行都是一个模型在一个域上的误差，明确seed和最佳epoch。再读paired_differences：对同seed计算expanded−narrow，负数表示expanded误差更低。先看方向是否一致，再看幅度。

across_seeds中的mean与sample_std，是三个seed的平均误差及这些均值之间的样本标准差（ddof=1）；它不是验证样本的误差分布标准差，也不是标准误或置信区间。三个seed不足以证明统计显著或普遍稳定。

## 证据边界

本轮复用已经用于选检查点的验证集，因此只是开发条件下的初始化敏感性研究。数据生成seed、split、规划seed均未改变；没有闭环仿真，没有检验不同训练seed下的驾驶表现。

即使三个seed都出现某种方向，也不能推断所有初始化或未知场景必然如此。如果某些指标方向反转，应如实报告，而不是只展示seed0。

该实验也没有隔离原域退化的具体机制：两组覆盖与训练统计量依然共同变化。初始化稳定性、归一化机制、闭环行为、泛化是不同问题。
