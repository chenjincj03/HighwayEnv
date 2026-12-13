# 第五课：把预测送回模型的多步 rollout

第四课学习的是 0.2 秒单步自车增量模型。本课冻结已经选定的第 224 轮模型与训练集标准化参数，不再训练或拟合统计量。先做离线、多步、给定动作的预测评估。

## 本轮核心区别

过去评估每条 transition 时，输入都来自真实当前帧：

```text
真实s0 + a0 → 预测s1
真实s1 + a1 → 预测s2
真实s2 + a2 → 预测s3
```

它测量的是各时刻的单步预测误差。即使显示了很多时刻，也不是从起点连续预测未来。

现在只在起点读取真实状态：

```text
真实s0 + a0 → 预测s1
预测s1 + a1 → 预测s2
预测s2 + a2 → 预测s3
```

后续速度、朝向、位置都来自自己的预测，不允许只传回预测位置、却悄悄使用真实速度或朝向。起点之后的真实状态只在预测完成后用来评分。

这里的 s 表示保存的运动学特征，不承诺它是完整 Markov 状态。

## 最重要的函数

`step05_rollout.py` 的 rollout 只接收初始特征、动作序列和预测函数，没有真实未来状态参数：

```python
current = initial.copy()
for action in actions:
    current = predict(current, action)
```

MLP 每一步用 `current[3:7]` 与当前动作构造输入，使用第四课保存的 X 参数标准化，再反变换预测增量、加回 current。没有新统计量，没有梯度更新。bicycle 和匀速基线也各自递归使用自己的预测。

另一函数 reset_reference 则显式用每个时刻的真实输入，作为单步参考。它只是对照，不是把真实数据掺入 rollout。

## 先运行

文件已放入仓库，不用新建或粘贴代码：

```powershell
Set-Location E:\Github\HighwayEnv
.\.venv\Scripts\python.exe -B world_model\step05_rollout.py --out artifacts/step05/practice
.\.venv\Scripts\python.exe -B world_model\step05_plot.py
```

默认读取 `artifacts/step02/practice` 与 `artifacts/step04/practice`，只读取 validation 的数据文件。脚本核对数据清单哈希是否匹配训练报告，使用已保存 checkpoint/scalers，不重新训练。输出目录必须是仓库内尚不存在的新目录。

## H 与窗口

H 是预测步数：1、5、10、15 步对应 0.2、1、2、3 秒。默认每个起点都需要有完整 15 步真实后续数据，因此 validation 的 25 步记录可产生起点 0..10，共 11 个窗口。

所有方法、预测方式、预测时域使用同一组起点。这样不会让 H=1 使用较多场景、H=15 只剩较容易或较长的场景。窗口重叠，因此 11 个窗口不是 11 个独立 episode。

第四课的单步结果使用全部 25 条验证转移，而这里 H=1 只使用这 11 个起点，所以平均值可能不同。若只指定 `--horizons 1`，窗口变成 25 个，可以复核第四课的单步结果；这是不同窗口协议，不能与默认 H=15 的固定窗口数混算。

窗口不会跨 episode，只有完整后续标签的起点会参与。最后一步可以恰好是 terminated、truncated 或 collector_cutoff 标记所在的有效转移，但不能在其后继续使用 reset 数据。太短的 episode 被记录为 skipped，不会偷偷拼接其他 episode。

## 动作序列是否属于未来信息泄漏

本课明确评估“给定一串动作，未来会怎样”。所以三个方法都收到记录中实际执行的同一串动作，这是已声明的条件。

真实未来状态不允许作为 rollout 输入。本课没有从真实未来状态生成候选动作，也没有评价其他动作下的反事实结果。未来 MPC 会提供候选动作序列，而非查询真实未来。

此时没有智能体在线选动作，没有仿真闭环执行，不是闭环驾驶性能评估。

## 输出怎么读

- `metrics.json`：各预测时域的平均终点位置/速度/朝向误差、样本数与窗口清单。不是整条轨迹平均误差 ADE。
- `predictions.csv`：所有窗口中每步的预测输入、预测位置、真实位置、动作和误差。
- `example.csv`：第一个窗口的 MLP 两种方式，便于只看一个例子。
- `rollout_errors.png`：运行绘图脚本后生成。实线是从起点连续预测，虚线是每一步重新输入真实状态的单步参考。

`reset_reference` 在 H=15 所显示的是起点之后第 15 个转移的单步误差：它提前得到真实第 14 步状态，仅预测接下来的 0.2 秒。这不能被称为“3 秒预测误差”，也不能与没有这个信息的 rollout 当作同等难度。

## 已验证结果

当前默认 validation 窗口上，MLP rollout 平均终点位置误差：

| H | 时长 | 误差 m |
| --- | ---: | ---: |
| 1 | 0.2秒 | 0.04140 |
| 5 | 1秒 | 0.27359 |
| 10 | 2秒 | 0.73447 |
| 15 | 3秒 | 1.50422 |

匀速在 3 秒时约 1.94302 米；已知名义运动公式的误差仍接近浮点精度。本次 MLP 的相对表现与第四课单步位置比较不同，说明必须按任务和时域评估。但只有一个验证 episode，不能声称普遍泛化或安全提升。

误差积累不是“单步误差简单乘以步数”：错误速度影响后续位移，错误朝向改变后续运动，新的预测输入还可能偏离训练分布。误差也可能抵消，不能保证曲线严格单调。

模型的 cos/sin 没有被偷偷投影回单位圆；本课保持第四课模型的原始行为，同时记录 orientation_norm 与平均偏离 1 的程度。加入投影是后续可以单独设计的对照，不与原始模型结果混用。

所有事件组都报告，碰撞标签只用于预测后的分组。发生碰撞时，这些自车模型都缺少完整周车交互或碰撞响应。若出现非有限预测，程序报错，不静默丢弃困难窗口。

## 第一轮学习任务

先看 example.csv 中 model=mlp 的两种 mode，在 horizon_step=2 时比较：

- rollout 的 input_x/input_y 是否等于它自己第一步的 x_pred/y_pred？
- reset_reference 的 input_x/input_y 是否等于 true_input_x/true_input_y？

先理解“第二步到底输入了谁的状态”，再讨论多步训练或改进。无需修改网络，也不需要重新训练第四课。

## 第二轮：校正运动特征的诊断对照

目的是检验速度、朝向预测误差的递归反馈是否影响位置结果。冻结同一个 checkpoint、scalers、起点和动作，不进行参数更新。

```powershell
.\.venv\Scripts\python.exe -B world_model\step05_rollout.py --motion-reset-diagnostic --out artifacts/step05/motion_reset
.\.venv\Scripts\python.exe -B world_model\step05_plot.py artifacts/step05/motion_reset
```

新模式叫 motion_reset，只用于 MLP：

```python
current = initial.copy()
for true_motion, action in zip(true_motion_sequence, actions):
    current[3:7] = true_motion  # vx、vy、cos_h、sin_h
    current = predict(current, action)
```

注意没有把 current[1:3] 换成真实 x/y；位置一直累加自己的预测增量。初始以外的真实运动特征属于额外真实未来信息，只有诊断时使用，实际从起点规划时不能假定能得到它们。它不是新的可部署预测方法，也不是已经改进的网络。

| 模式 | 后续位置从哪里来 | 后续速度/朝向从哪里来 |
| --- | --- | --- |
| rollout | 自己的预测 | 自己的预测 |
| motion_reset | 自己的预测 | 真实值 |
| reset_reference | 真实值 | 真实值 |

当前同一验证窗口集的实际位置误差为：

| 时域 | rollout m | motion_reset m |
| --- | ---: | ---: |
| 0.2秒 | 0.04140 | 0.04140 |
| 1秒 | 0.27359 | 0.20538 |
| 2秒 | 0.73447 | 0.48175 |
| 3秒 | 1.50422 | 0.69468 |

第一步相同，因为它们最初都从同一真实状态出发。后续校正运动输入在这批数据上降低了误差，但没有消除误差：每步预测的位移增量仍然可能有误，而位置误差仍然累积。

本模型不将绝对 x/y 输入网络，所以 motion_reset 的每步预测位移增量等于 reset_reference 对应时刻的预测位移增量。但两者绝对位置不同：前者累积过去的误差，后者每步重置位置。对任一窗口，motion_reset 最终的**有符号位置误差向量**等于沿途 reset_reference 单步位置误差向量之和；不能把各步的误差距离直接相加。

这是限定协议下的干预对照。不能把两个平均误差的差值或比例直接解释为“某类误差占总误差的百分比”，因为递归系统存在交互和误差抵消。现在也没有分别校正速度与朝向，不能拆分二者各自贡献。只有一个验证 episode，仍不能得出普遍性结论。

诊断输出的 example.csv 新增 input_vx/vy/cos_h/sin_h、true_input_* 与 pred_*。查看 motion_reset 在第 2 步的输入：位置应等于它自己上一步的预测，运动特征应等于相应真实输入。原 rollout 仍递归使用全部预测特征，原结果不会覆盖。

下一课：[第六课：MPC 动作选择与闭环执行](LESSON06.md)。
