# 第十课补充：冻结后的新参数场景评测

同环境重算解决了计算可重复性，本轮检验冻结方案在新参数组合下的行为。它不是视觉课程，也没有增加模型或重训。

## 先写协议，再运行

开发场景S0～S3使用gap=20/35米、前车速度12/18m/s。新场景固定为：

| 条件 | 初始中心距/m | 前车速度/(m/s) |
| --- | --- | --- |
| H0 | 25 | 14 |
| H1 | 25 | 16 |
| H2 | 30 | 14 |
| H3 | 30 | 16 |
| H4 | 40 | 14 |
| H5 | 40 | 16 |

每组规划seed=101、102，比较physics、original、narrow、expanded四种自车预测器，共6×2×4=48次运行。模型仍只有一个训练seed；不把两种规划seed当作两次训练。条件设计参考了开发经验，但实际结果在协议固定前未查看。

自车初速/目标速度25m/s，8秒、40步、H=10、64候选和所有代价权重保持不变。物理和三个MLP的初始状态、首轮候选数组配对检查；执行分叉后后续查询条件不相同。

主指标仍为completed：到时限且无记录碰撞或驶出道路。新增辅助指标在运行前确定：

- center_left_target_lane：任一初始或控制步结束采样点满足自车中心abs(y)>2米。
- completed_center_within_target_lane：completed且上述标志为false。

2米来自当前4米车道宽度的一半。这里只检查采样中心，不检查车身包络，也不保证两采样间未越界；名称不能简化成“安全车道内跟车成功”。不按新辅助指标修改第八、九课的历史完成计数。

```powershell
.\.venv\Scripts\python.exe -B world_model\step10_holdout.py --stage prepare --out artifacts/step10/holdout
.\.venv\Scripts\python.exe -B world_model\step10_holdout.py --stage run --out artifacts/step10/holdout
.\.venv\Scripts\python.exe -B world_model\step10_holdout.py --stage inspect --out artifacts/step10/holdout
```

prepare不步进环境，保存protocol.json与校验摘要，冻结模型/统计量/训练报告/实现源码。run核对后创建启动标记并逐项执行，拒绝重复启动或静默跳过部分失败；若中途运行错误，保留进度并记录该次未完成，不将其当完整评测。inspect只读取结果。

## 如何读结果

先看每方法12次的完成/碰撞计数，再看同一条件同一seed下narrow与expanded的完成差异和辅助车道统计。6个参数条件各重复2个规划seed，不是12个独立交通场景；四模型也不是4份独立场景。所有预定条件和失败均保留，不挑最好看的子集。

运行后的参数组合已经被观察。若以后据此调参，这批条件就用于开发；后续验证仍需另设新保留集。运行前锁协议不能消除场景设计受到开发经验影响这一事实。

本轮最多支持“同一恒速前车环境中新距离/速度组合的有限迁移证据”，不支持急刹、切入、多车交互、真实交通安全率或多训练seed稳定性。部分条件是旧参数范围内插值，40米距离是旧35米边界外的新点，不能全部称为强分布外泛化。

报告会另外保存48次执行的episodes.csv、所有失败上下文、逐步CSV、首轮预测和配对完成差异。原模型、原报告与原始S0～S3结果保持不变。
