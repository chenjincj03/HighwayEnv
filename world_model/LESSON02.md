# 第二课：什么是一条正确的训练样本

本课只采集和检查数据，不训练网络。所有新文件与运行结果都保存在 E 盘仓库内。第一课已经理解动作、时间、观测和结束原因；现在把它们组成后续模型能使用的数据。

## 第一轮学习：先看一条 transition

一条样本的骨架是：

`(episode_id, t, 当前运动学特征, 动作, 下一时刻运动学特征, 结束标记)`

例如第 0 局、第 0 步：在 0 秒读取特征，执行动作，0.2 秒之后再读取特征。动作夹在两个时刻之间，标签是执行动作之后的结果。特征里没有执行该动作后的未来信息。

本课使用仿真内部的车辆运动学特征作为一种特权数据。它包含观测范围外的车辆，不能声称是感知模型的输出，也没有包含背景控制器的全部内部信息，因此不称为完整 Markov 状态。

先运行采集器，再只读一个样本：

```powershell
Set-Location E:\Github\HighwayEnv
.\.venv\Scripts\python.exe -B world_model\step02_collect.py --out artifacts/step02/practice
.\.venv\Scripts\python.exe -B world_model\step02_inspect.py artifacts/step02/practice
```

不用新建或粘贴文件。默认采集 6 局，每局种子不同，最多 30 步，环境时长限制仍是 5 秒。输出目录必须不存在；重跑时换目录名并在查看命令中同步修改。

本轮只需要回答三个问题：

1. 为什么 entity_states 比 actions 多一个时间位置？
2. 为什么动作不放在状态数组的最后一帧之后？
3. episode_000 的车辆 ID=1 与 episode_001 的车辆 ID=1，是同一辆车吗？

## 文件与数组

每局单独一个 `episode_000.npz`，不会把 reset 前后的两个时刻拼在一起。`manifest.json` 记录配置、特征顺序、版本、采集器哈希、种子、行为、划分和文件清单；`validation.json` 是数据校验结果。

设该局实际执行 T 次动作，场景实体数 N，观测槽位数 V=5：

| 字段 | 形状 | 意义 |
| --- | --- | --- |
| episode_id / seed / split | 标量 | 局编号、随机种子、数据划分 |
| entity_ids | N | 固定槽位对应的局内 ID；0 是自车 |
| entity_states | (T+1,N,7) | 固定实体顺序的运动学特征 |
| observations | (T+1,5,7) | 环境实际返回的排序、筛选和填充后的观测 |
| observed_entity_ids | (T+1,5) | 每个观测槽位对应的局内实体 ID，填充行用 -1 |
| times | T+1 | 环境时间，单位秒 |
| actions | (T,2) | 归一化的自车控制量 |
| requested_controls | (T,2) | 请求加速度 m/s² 与转向角 rad |
| applied_controls_last_substep | (T,2) | 最后一个积分子步后的自车动作，不是整步控制历史 |
| rewards | T | 环境返回的奖励 |
| terminated / truncated | T | 环境终止与时长截断 |
| collector_cutoff | T | 采集步数耗尽，但环境尚未结束 |
| crashed / on_road | T | 执行动作后的事件诊断 |

7 个特征仍是 `[presence,x,y,vx,vy,cos_h,sin_h]`。坐标是绝对坐标，不归一化、不裁剪；注意 vx/vy 是速度分量，不是车速标量。

读取第 t 条样本：

```python
features_now = data['entity_states'][t]
action = data['actions'][t]
features_next = data['entity_states'][t + 1]
```

这给出一种“使用全场景运动学特征”的建模方式。如果后续改用 observations 作为模型输入，不能悄悄将不可见车辆的特征塞进输入。本课保留两套数组是为了检查对应关系，训练输入范围到模型课再明确选择。

## 第二轮学习：固定 ID 怎样解决排序问题

每次 reset 后，采集器保留该局全部车辆对象的引用，建立固定列表。列表第 0 项是自车，剩余车辆编号 1..N-1。随后所有运动学快照沿用这个列表，观察结果的排序变化不会改变实体槽位。

这里使用的是仿真对象的已知身份，不是视觉跟踪算法。ID 在每一局重新分配，实体唯一键是 `(episode_id, entity_id)`，不能仅靠 entity_id 跨局识别车辆。

可以沿着一辆车检查两个相邻时刻，不用新建脚本：

```powershell
.\.venv\Scripts\python.exe -B world_model\step02_inspect.py artifacts/step02/practice --entity 1
.\.venv\Scripts\python.exe -B world_model\step02_inspect.py artifacts/step02/practice --entity 8
```

`--entity` 指定的是局内实体 ID，而不是观测行号。查看器用 `observed_entity_ids` 查找它此时所在的观测行；找不到时仍可在仿真运动学记录中查看。缺席可能来自距离或槽位数量限制，不能只凭缺席判断车辆被删除。

`observed_entity_ids[t]` 则回答另一件事：此时第 r 个观测槽位对应哪个实体？例如从 `[0,3,1,-1,-1]` 变成 `[0,1,3,-1,-1]`，表示 ID=1 和 ID=3 的观测排序交换，而不是两辆车的位置瞬移。这是示意，不保证每次短实验都发生交换。

本采集器只支持当前 HighwayEnv 的固定车辆数量，遇到车辆新增或移除会报错。未来扩展到出生/消失实体时，需要全局身份表和有效性 mask，不能沿用这个简化假设。

## 第三轮学习：结束标记与划分

采集顺序始终是“读当前特征 → 执行动作 → 保存下一帧和结束标记 → 判断是否退出”。因此引发终止的最后一条有效 transition 会保留。

如果 max_steps 用完但环境两个标记都为 False，就把最后一条的 collector_cutoff 设为 True。它表示采集器停止，不伪造为环境终止。三者任一触发都停止该局，不能接上新一局的 reset 观测作为后继。

默认 6 局按整局分成 4 train、1 validation、1 test；各局 seed 不同。相邻帧高度相关，所以不能打散相邻帧后假装得到独立测试集。归一化与任何需要拟合的数据处理都应只在训练集拟合，后续课程再实现。

### 当前 practice 数据的实际划分

| 划分 | episode / seed | transition 数 |
| --- | --- | ---: |
| train | 0、1、2、3 | 11+15+18+19=63 |
| validation | 4 | 25 |
| test | 5 | 17 |
| 合计 | 6局 | 105 |

划分单位是整局，不是固定比例的 transition，所以 4/6 局不意味着 4/6 条样本。训练集内部仍可以打乱样本组成 mini-batch；需要避免的是把同一条轨迹的相邻样本分散到训练和独立评估中。

例如 `(s0,a0,s1)` 进训练集，紧邻的 `(s1,a1,s2)` 进验证集，两条样本不仅来自同一局，还共享一帧状态。这样不适合声称评估了新 episode 的泛化。

train 用于拟合模型参数；validation 用于选模型、调参数和决定训练停止；test 留给最终固定方案的评估。如果看了 test 的结果再反复选方案，它就承担了 validation 的作用。均值、标准差等数据处理参数也只能在训练集拟合，再原样应用到其他集。

不同 seed 是本课控制整局划分的一种办法，但不保证场景在语义上充分不同。这里只有 6 局，且训练局全部任务终止、验证局达到时长截断；它用于流程教学，不能作为可靠的泛化基准。正式实验还需扩大样本并设计场景覆盖。

默认每局使用同一种 block_random 行为：每 3 个控制步重新采样一次动作，在块内保持。这个行为是探索数据用的脚本，不是专家策略；撞车或驶出道路不代表代码错误，但会影响数据分布，需要如实统计。固定 profile 也能用于对照：coast、accelerate、brake、turn_right、turn_left。当前 6 局只能验证数据流程，不能证明场景覆盖或泛化能力，也不应直接用于报告模型性能。

## 检查器在检查什么

```powershell
.\.venv\Scripts\python.exe -B world_model\step02_check.py artifacts/step02/practice
```

检查器重新读取保存的数据，不运行环境，检查时间与形状、动作映射、实体与观测对应、结束原因、局与 seed 是否重复、是否跨越 episode 结束、划分是否完整。

检查通过说明这些结构与一致性条件满足，不是对全部数据正确性的数学证明，也不能证明数据足够多、行为足够好或已经覆盖困难场景。其 ending 检查主要验证标记位置与规则，不能取代对采集循环、原始轨迹与来源的核对。

重点阅读顺序：先 `step02_inspect.py` 的一个样本，再读 `step02_collect.py` 的 collect_episode 循环，最后读 snapshot 的身份处理。暂时不用逐行理解检查器。

本课完成标准：能解释一条样本中每个时刻的意义，指出实体身份与观测排序的区别，并能说明一个 episode 为什么停止以及属于哪个数据集。

下一课：[第三课：物理预测基线](LESSON03.md)。
