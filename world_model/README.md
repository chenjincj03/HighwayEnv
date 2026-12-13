# 第一课：用受控实验理解 HighwayEnv

课程下一步：[第二课：正确的数据采集与实体身份](LESSON02.md)。第一课保留原有实验用于复习。

后续：[第三课：物理预测基线](LESSON03.md)。

[第四课：学习单步运动变化](LESSON04.md)。

[第五课：多步预测与误差积累](LESSON05.md)。

[第六课：MPC 动作选择与闭环执行](LESSON06.md)。

[第七课：MLP 接入 MPC](LESSON07.md)。

[第八课：系统评测与失败分析](LESSON08.md)。

[第九课：数据覆盖的对照实验](LESSON09.md)。

[第十课：实验报告与可复现性](LESSON10.md)。

## 项目定位

这是基于 HighwayEnv 的学习动力学与 MPC 研究项目。HighwayEnv 提供交互环境；我们实现数据、预测模型、规划和评测。第一课只验证接口及运动规律，没有训练模型，也不构成论文复现。后续依次完成数据采集、物理基线、单步/多步学习模型、MPC、公平对照与一个针对性改进。

本课代码位于仓库的 `world_model/`，不需要修改 HighwayEnv 源码。运行输出统一保存在仓库内的 `artifacts/`；`artifacts/` 和 `.venv/` 已加入 Git 忽略规则。脚本会拒绝向仓库外输出。

## 运行

迁移后使用 E 盘新建的环境。在 PowerShell 执行：

```powershell
Set-Location E:\Github\HighwayEnv
.\.venv\Scripts\python.exe -B world_model/step01_inspect.py --out artifacts/step01/my_empty
.\.venv\Scripts\python.exe -B world_model/step01_inspect.py --vehicles 8 --out artifacts/step01/my_traffic
```

Windows 上 `noise` 源码安装可能需要 Microsoft C++ Build Tools；本次使用 Conda-forge 的 Python 3.11 预编译包重建依赖，没有复制旧虚拟环境的启动器。包来源：https://anaconda.org/conda-forge/noise 。不需要为了使用 Python 接口而学习 C++。

环境 `.venv` 使用 D 盘 Anaconda Python 3.11 创建，并复用其基础数值依赖；不是完全独立于系统 Python 的环境，但不再依赖旧 `Documents\Codex` 路径。脚本优先导入所选 E 盘仓库，记录实际导入路径与 commit。也可以显式传 `--repo E:\Github\HighwayEnv`。不需要 PyTorch 或 GPU。输出目录必须不存在，重复执行需更换输出目录名。

`pip install -e .` 是安装环境的正常途径；不要因为 `import highway_env` 能找到模块，就认定依赖完整。如果出现依赖错误，先看 `python -c "import sys; print(sys.executable)"`，确认正在使用哪个解释器。

## 先预测，再运行

三次实验都重新用相同 seed 初始化，且检查所有车辆的初始位置、速度、朝向一致。三组各运行 5 个控制步，即 1 秒，碰撞或驶出道路会提前结束。

| 实验 | 归一化动作 [纵向, 转向] | 本课明确配置后的物理量 |
| --- | --- | --- |
| A_coast | [0, 0] | 加速度 0 m/s²，转向角 0 rad |
| B_accelerate | [0.3, 0] | 加速度 0.9 m/s²，转向角 0 rad |
| C_steer | [0, 0.1] | 加速度 0 m/s²，转向角 0.02 rad |

运行前写下你的预测：A 的车会停下吗？B 的速度增加多少？C 的速度大小与速度方向是否都改变？先预测再对照 CSV，能暴露概念上的误解。

## 五个必须理解的概念

### 1. 仿真器与学习模型

现在调用 `env.step(action)` 是让仿真器按既定规则演化。后续 `model(state, action)` 是用数据学出的近似预测。训练标签来自环境，规划中的候选未来来自模型；两者不能混用。

### 2. 归一化动作与物理动作

本课显式设置加速度范围 [-3,3] m/s²、转向范围 [-0.2,0.2] rad，因此 a=3u₀、δ=0.2u₁。这里转向控制的是角度，不是方向盘角速度。零动作是零加速度/零转向，不是目标速度为零。

CSV 同时保留请求物理动作与最后一个积分子步后的车辆动作。发生碰撞或速度限制时，车辆内部可能覆盖请求动作。最后一个动作值不代表所有子步的完整控制历史。

### 3. 控制时间与积分时间

控制频率 5 Hz，所以一次 `step()` 推进 0.2 秒；积分频率 15 Hz，所以每次控制步执行 3 次积分，每次 1/15 秒。本课用可整除的频率，避免整数除法导致不一致。

无碰撞、无速度限制、直线行驶时，B 在 1 秒后速度应增加约 0.9 m/s。位置更新使用离散积分，不能要求它与连续公式 x=x₀+v₀t+at²/2 精确相等。当前源码每个积分子步先按原速度更新位置，再更新速度。

### 4. 观测与仿真状态

每个观测行为 [presence,x,y,vx,vy,cos_h,sin_h]。本课明确使用绝对坐标、不归一化、不裁剪；位置单位为米，速度单位为 m/s。presence=0 是填充行，不是一辆静止在原点的车。

观测中的 vx、vy 是平面速度分量；CSV 的 speed 是车辆速度标量。CSV 的 heading 是车身朝向，当前运动模型存在侧偏角，不能总把速度方向等同于车身朝向。

脚本通过 `env.unwrapped.vehicle` 读取仿真状态进行诊断，这是特权信息，不是感知系统的输出，也不包含真实传感器误差。后续即使保留状态输入，也要在报告里说明。

运动学观测按距离排序。同一行跨帧可能不是同一辆车；本课保存的原始观测只能用于探查，不能直接把同行当成同一实体生成训练标签。第二课再设计持久车辆 ID。

### 5. 终止与截断

本课开启 offroad_terminal：碰撞或驶出道路可造成 terminated；达到时长上限会造成 truncated。后续采样遇到任一信号都需要结束该 episode，但价值估计等算法处理二者时还需区分其语义。

## 输出怎么读

- `summary.json`：解释器、依赖版本、源码路径与 commit、完整配置、三组位移和速度变化。
- `A_coast.csv` 等：每一个 transition 的前后状态、时间、动作、奖励和结束标记。角度均为 rad。
- `*_observations.npz`：包含初始观测和每步之后的观测，总长度为实际步数+1；另存初始车辆状态，方便核对三组起点。

第一遍用零背景车辆隔离自车运动；第二遍加入 8 辆车，观察环境如何控制背景交通。这个顺序是为了分离因素。两组都没有学习模型，不要把它们报告为模型性能。

## 本课完成标准

1. 能解释 A 的位移与速度、B 的速度增量、C 的横向运动。
2. 能指出每次 step 中有几次积分，为什么标签的时间间隔是 0.2 秒。
3. 能区分归一化动作、物理请求动作和实际车辆动作。
4. 能说明观测里哪些行有效、为什么同行不能自动对应同一辆车。
5. 能读出一次结束是任务终止还是时长截断。

建议先打开 summary.json 和 B_accelerate.csv，把实测结果用自己的话解释一遍。遇到不符合预测的现象，先查配置、坐标、积分与结束条件，再讨论模型。下一课才开始正式数据采集。

## 定向源码阅读

按调用顺序阅读，不必通读仓库：

1. `highway_env/envs/common/abstract.py`：`step`、`_simulate`。
2. `highway_env/envs/common/action.py`：`ContinuousAction.get_action`、`act`。
3. `highway_env/vehicle/kinematics.py`：`Vehicle.step`、`clip_actions`。
4. `highway_env/envs/common/observation.py`：`KinematicObservation.observe`。
5. `highway_env/envs/highway_env.py`：车辆创建、终止与奖励。

源码是当前版本行为的依据。仓库 `scripts/README.md` 中部分旧版训练示例说明可能过时，本课不用它决定依赖版本。

## 已完成的本地验证（2026-11-20）

使用你本地仓库 `E:\Github\HighwayEnv`，commit 前缀 `37c84a3`，版本 `1.12.2.dev0`，Gymnasium 1.4.0。脚本分别在 0 辆和 8 辆背景车辆下完整运行，通过相同初始状态、时间间隔和积分次数检查。六个短实验均未提前结束。原仓库未修改。

seed=0 时，无背景车辆实验得到：

| 实验 | 1秒纵向位移 m | 横向位移 m | 速度标量增量 m/s | 朝向增量 rad |
| --- | ---: | ---: | ---: | ---: |
| A | 25.000 | 0.000 | 0.000 | 0.000 |
| B | 25.420 | 0.000 | 0.900 | 0.000 |
| C | 24.950 | 1.415 | 0.000 | 0.100 |

加入 8 辆车时，这个 seed 下的一秒自车运动数值相同。这只说明这个很短的场景没有改变自车执行结果，不能据此得出交通交互不重要的结论。

Gymnasium 1.4.0 的检查器提示上游相邻 step 的 info 中共享了对象。本课不保存或修改 info，使用独立的标量日志和复制的观测；实验正常结束。这条上游警告仍保留在运行输出中。后续若采集 info，需要深拷贝或针对来源字段处理，不能存其可变引用。

包内 `verified_empty/` 与 `verified_traffic/` 是实际验证日志。检查 B 的位置增量为什么是 25.42 而不是连续公式的 25.45，是本课一个有价值的源码阅读练习。
