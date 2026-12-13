# 第四课：学习单步运动变化的小型 MLP

前面两种方法是手写规则。本课开始让神经网络从训练集样本中拟合运动变化。先学习一个 0.2 秒单步自车模型，不预测周车，不做视频生成或闭环规划。

## 本轮先理解 X 和 Y

第二课每条样本已经包含 `current`、`action`、`next`。我们将其转为：

```text
X = [vx, vy, cos_h, sin_h, u_accel, u_steer]
Y = [dx, dy, dvx, dvy, dcos_h, dsin_h]
```

其中 `dx = x_next - x_current`，其他分量同理。这是相邻帧的变化量，不是与第三课物理模型之间的误差，也不是网络输出的导数。得到变化量后，用 `当前特征 + 预测变化量` 还原下一帧。

虽然本模型叫 residual MLP，这里的 residual 指“下一帧相对于当前帧的增量”，不是在 bicycle 预测上叠加补偿。

presence 对自车始终是 1，不需要学习；episode_id、entity_id、step 也不作为输入。绝对 x/y 被排除，是为了先研究不依赖世界原点的局部运动。保持其他条件相同，把轨迹整体平移 100 米，不应改变这一小步的位移预测。

但这并不意味着所有自动驾驶行为都与位置无关。道路边界、周车交互和碰撞都可能影响结果；当前模型没有这些输入，不能期待它完整预测这些现象。保留全部训练转移，并单独报告碰撞/非碰撞误差。

### 命令一：只查看样本，不训练

```powershell
Set-Location E:\Github\HighwayEnv
.\.venv\Scripts\python.exe -B world_model\step04_data.py
```

本批数据输出 `X shape=(63,6)`、`Y shape=(63,6)`：63 条训练转移，每条输入 6 个数、标签 6 个数。X、Y 列数相等只是当前设计，它们每一列的含义不同，不是把输入原样复制当标签。

第一个样本中：

```text
x_current = 232.103686655...
x_next    = 237.099852934...
dx        = 4.996166279...
```

本轮只看 current、action、next、X、Y，尝试手算 dx 和 dy。先不必理解后面的网络和训练循环。

## 标准化具体发生在哪里

`step04_data.py` 的 fit_scaler 对训练 X 的每一列计算均值和总体标准差。训练 Y 的各个增量列也单独计算一套统计量。输入、输出不是同一套均值和标准差。

训练前：`X_scaled=(X-X_mean_train)/X_std_train`，`Y_scaled=(Y-Y_mean_train)/Y_std_train`。

常量列的标准差小于 1e-8 时，有效除数设为 1，避免除零；raw_std 仍保存原始值。验证集原样使用训练集得到的两套参数，不重新拟合。

推理后：`delta=Y_pred_scaled*Y_std_train+Y_mean_train`，再加回当前帧，得到物理单位下的下一帧。

网络在标准化后的增量空间优化 MSE，不能把日志中的 loss=0.08 直接读成 0.08 米。位置、速度、朝向误差要在反标准化和重建之后另外计算。

## 模型与训练循环

结构：`6 → Linear(32) → ReLU → Linear(32) → ReLU → Linear(6)`，共 1,478 个参数。使用已存在的 CPU PyTorch，在当前小数据上全批量训练，未增加 GPU 依赖。

一次参数更新的核心是：

```python
optimizer.zero_grad()                 # 清空上一轮的梯度
prediction = model(x_train)           # 前向计算
loss = loss_fn(prediction, y_train)   # 计算标准化增量的MSE
loss.backward()                      # 计算各参数的梯度
optimizer.step()                     # Adam更新参数
```

epoch=0 表示更新前的检查，随后默认更新 300 次。每轮在 train 与 validation 上记录损失，但只有 train 参与反向传播。依据最低 validation 标准化增量 MSE 选择 checkpoint，而不是固定使用最后一轮。

## 命令二：理解样本后再运行训练

```powershell
.\.venv\Scripts\python.exe -B world_model\step04_train.py --out artifacts/step04/practice
```

默认读取第二课的 practice 数据，只加载 train 和 validation 的 NPZ 内容，不加载 test 数据文件。输出目录必须是仓库内不存在的新目录。

输出：

- `history.csv`：每轮 train_loss、validation_loss。
- `scalers.json`：只在训练集拟合的输入/增量均值与标准差。
- `model.pt`：按 validation 损失选出的参数及结构信息。
- `predictions.csv`：同一批样本上 MLP、匀速、运动学方法的物理位置和误差。
- `metrics.json`：选择依据、超参数、版本、数据与脚本哈希，以及各方法、各事件组的物理误差。

模型参数来自训练集，checkpoint 选择来自验证集，最终测试集暂不使用。不要反复看 test 来挑超参数。

## 已完成的固定配置验证

默认 seed=0、hidden=32、lr=0.001、epochs=300；63 条训练、25 条验证。最佳 checkpoint 为第 224 轮，选择依据是 6 个标准化增量维度的平均 MSE。

本例全批量训练，每个 epoch 更新一次参数；epoch=0 是更新前的记录。日志每 50 轮打印一次，但 history.csv 保存每一轮，所以未打印的第 224 轮也能被选中。第 224 轮 train_loss=0.06879636、validation_loss=0.07574012；第 300 轮分别为 0.05967901 和 0.08001665。程序跑完 300 轮后恢复第 224 轮权重，再生成最终指标，因此这是保存并恢复最佳 checkpoint，不是提前停止训练。

绘制已经保存的历史，不重新训练：

```powershell
.\.venv\Scripts\python.exe -B world_model\step04_plot.py
```

输出 `artifacts/step04/practice/learning_curve.png`，左图显示全程，右图放大后半段。若看其他运行，可给脚本传该运行目录作为位置参数。

| 方法 | validation 平均位置误差 m | validation 平均速度向量误差 m/s | validation 平均朝向误差 rad |
| --- | ---: | ---: | ---: |
| MLP | 0.05401 | 0.12692 | 0.002861 |
| 匀速 | 0.03659 | 0.27687 | 0.008043 |
| 已知运动学 | 约浮点误差 | 约浮点误差 | 约浮点误差 |

MLP 的验证位置指标没有超过匀速，速度与朝向指标更低。标准化后的综合训练目标不等于单独的位置指标；训练损失下降也不能保证所有验证指标都改善。当前数据少、验证只有一局、训练有碰撞转移而验证没有，不能据此推断神经网络普遍不如匀速模型，也不能用本次结果声称泛化提升。保留该固定结果，不为了展示优势反复挑 seed。

cos/sin 输出目前没有施加单位圆约束，模型也尚未做多步 rollout；这些是后续必须考虑的建模问题。本课只检查单步学习流程。

## 第一轮完成标准

能指出 X 的 6 列分别来自哪里，解释 Y 的 6 列为何是相邻帧差值，并能手算第一条数据的 dx、dy。到这一步再继续讲标准化、网络结构和梯度更新。

下一课：[第五课：多步预测与误差积累](LESSON05.md)。
