"""Lesson 10: archive development evidence and generate a traceable report.

Reads the default lesson-09 results; does not train, simulate, install packages,
or publish. --verify checks an existing archive against the current workspace.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def inside(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path must stay inside this repository: {path}")
    return path


def verify(folder):
    manifest = read(folder / "manifest.json")
    failures = []
    if manifest["schema_version"] != 1:
        raise ValueError("Unknown archive schema")
    for group, base in [("evidence_hashes", ROOT), ("output_hashes", folder)]:
        for relative, expected in manifest[group].items():
            path = inside(base / relative)
            if not path.is_relative_to(base.resolve()):
                raise ValueError("Archive path escapes its intended directory")
            if not path.is_file() or sha(path) != expected:
                failures.append(f"{group}: {relative}")
    if failures:
        raise ValueError("Missing/changed files:\n" + "\n".join(failures))
    with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid source snapshot CRC")
    print(f"Verified evidence files: {len(manifest['evidence_hashes'])}")
    print(f"Verified generated files: {len(manifest['output_hashes'])}")
    print("PASS: archive files and current workspace evidence match their recorded hashes.")
    return manifest


def metric(report, collection, model, domain, horizon=None):
    return next(r for r in report[collection] if r["model"] == model and r["domain"] == domain
                and (horizon is None or r["horizon_step"] == horizon))


def plot_tradeoff(report, path):
    os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts/matplotlib-config")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    names = ["original", "narrow", "expanded"]
    for ax, collection, horizon, title in [(axes[0], "one_step", None, "One-step position error (0.2 s)"),
                                           (axes[1], "rollout", 5, "Free-rollout endpoint error (1 s)")]:
        for j, (domain, label, color) in enumerate([("original_validation", "Old validation", "#2563eb"),
                                                   ("new_validation", "New validation", "#ea580c")]):
            values = [metric(report, collection, name, domain, horizon)["mean_position_error_m"] for name in names]
            bars = ax.bar(np.arange(3) + (j - 0.5) * 0.36, values, width=0.36, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
        ax.set_xticks(range(3), names)
        ax.set(title=title, ylabel="Mean position error (m)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=8)
    fig.suptitle("Development validation: broader coverage has a tradeoff (one training seed)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def reproduction_script():
    # This is saved as a reviewable script; it is NOT executed by the report tool.
    root_literal = str(ROOT).replace("'", "''")
    return "\n".join([
        "# Run manually after reviewing. Uses the existing repo interpreter; does not install dependencies.",
        "$ErrorActionPreference = 'Stop'", f"$repoRoot = '{root_literal}'",
        "Set-Location -LiteralPath $repoRoot",
        "$pythonExe = Join-Path $repoRoot '.venv/Scripts/python.exe'",
        "$runRoot = Join-Path $repoRoot 'artifacts/step10/reproduction'",
        "if (Test-Path -LiteralPath $runRoot) { throw 'Reproduction output already exists; choose a new path.' }",
        "function Run-Python {", "    param([string[]]$PythonArgs)",
        "    & $pythonExe -B @PythonArgs", "    if ($LASTEXITCODE -ne 0) { throw 'Python command failed; stopped.' }", "}",
        "Run-Python -PythonArgs @('world_model/step02_collect.py','--out',\"$runRoot/data02\",'--episodes','6','--max-steps','30','--vehicles','8','--seed','0','--profile','block_random')",
        "Run-Python -PythonArgs @('world_model/step04_train.py','--data',\"$runRoot/data02\",'--out',\"$runRoot/model04\",'--epochs','300','--hidden','32','--lr','0.001','--seed','0')",
        "Run-Python -PythonArgs @('world_model/step08_evaluate.py','--model',\"$runRoot/model04\",'--out',\"$runRoot/eval08\",'--cases','S0','S1','S2','S3','--seeds','0','--duration','8','--max-steps','40','--horizon','10','--candidates','64')",
        "Run-Python -PythonArgs @('world_model/step09_data.py','--base',\"$runRoot/data02\",'--out',\"$runRoot/data09\")",
        "foreach ($arm in @('narrow','expanded')) {",
        "    Run-Python -PythonArgs @('world_model/step04_train.py','--data',\"$runRoot/data09/$arm\",'--out',\"$runRoot/models/$arm\",'--epochs','300','--hidden','32','--lr','0.001','--seed','0')", "}",
        "Run-Python -PythonArgs @('world_model/step09_compare.py','--data',\"$runRoot/data09\",'--models',\"$runRoot/models\",'--original',\"$runRoot/model04\",'--base',\"$runRoot/data02\",'--out',\"$runRoot/prediction_comparison\")",
        "foreach ($arm in @('narrow','expanded')) {",
        "    Run-Python -PythonArgs @('world_model/step08_evaluate.py','--model',\"$runRoot/models/$arm\",'--out',\"$runRoot/closed_loop/$arm\",'--cases','S0','S1','S2','S3','--seeds','0','--duration','8','--max-steps','40','--horizon','10','--candidates','64')", "}",
        "Run-Python -PythonArgs @('world_model/step09_closed_loop_compare.py','--runs',\"$runRoot/closed_loop\",'--models',\"$runRoot/models\",'--reference',\"$runRoot/eval08\",'--original',\"$runRoot/model04\",'--out',\"$runRoot/closed_loop_comparison\")",
        "Write-Host 'Fresh computation finished. Compare physical metrics with the archived report; paths/timings/hashes can differ.'", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/step10/report"))
    parser.add_argument("--verify", type=Path, help="Verify an existing report archive without writing")
    args = parser.parse_args()
    resolve = lambda p: inside(p if p.is_absolute() else ROOT / p)
    if args.verify:
        verify(resolve(args.verify))
        return
    output = resolve(args.out)
    pred_folder = ROOT / "artifacts/step09/prediction_comparison"
    loop_folder = ROOT / "artifacts/step09/closed_loop_comparison"
    pred, loop = read(pred_folder / "metrics.json"), read(loop_folder / "metrics.json")
    pred_protocol = read(pred_folder / "protocol.json")
    for report, flags in [(pred, ["common_validation_identical", "saved_scalers_match_train_statistics", "frozen_files_unchanged"]),
                          (loop, ["matched_planning_protocol", "matched_initial_states", "matched_first_candidate_sets",
                                  "physics_trace_regression_passed", "frozen_files_unchanged"])]:
        if not all(report[f] for f in flags) or report["test_payloads_loaded"]:
            raise ValueError("Invalid comparison integrity flags")
    evidence = {}

    def remember(path, expected=None):
        path = inside(path)
        value = sha(path)
        relative = path.relative_to(ROOT).as_posix()
        if expected is not None and value != expected:
            raise ValueError(f"Evidence changed since comparison: {relative}")
        if relative in evidence and evidence[relative] != value:
            raise ValueError(f"Conflicting evidence identity: {relative}")
        evidence[relative] = value

    for mapping in [pred_protocol["input_hashes"], loop["input_hashes"]]:
        for name, expected in mapping.items():
            remember(Path(name), expected)
    remember(ROOT / "world_model/step09_compare.py", pred_protocol["comparison_script_sha256"])
    remember(ROOT / "world_model/step09_closed_loop_compare.py", loop["comparison_script_sha256"])
    for name, expected in pred_protocol["evaluator_hashes"].items():
        remember(ROOT / "world_model" / name, expected)
    for folder in [ROOT / "artifacts/step04/practice", ROOT / "artifacts/step09/models/narrow", ROOT / "artifacts/step09/models/expanded"]:
        remember(ROOT / "world_model/step04_train.py", read(folder / "metrics.json")["training_script_sha256"])
    for folder in [ROOT / "artifacts/step08/practice", ROOT / "artifacts/step09/closed_loop/narrow", ROOT / "artifacts/step09/closed_loop/expanded"]:
        for name, expected in read(folder / "protocol.json")["implementation_hashes"].items():
            remember(ROOT / "world_model" / name, expected)
    source_files = sorted([*ROOT.joinpath("world_model").glob("*.py"), *ROOT.joinpath("world_model").glob("*.md"),
                           *ROOT.joinpath("highway_env").rglob("*.py"), ROOT / "pyproject.toml", ROOT / "LICENSE", ROOT / ".gitignore"])
    for path in source_files:
        remember(path)
    for folder in [pred_folder, loop_folder]:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in [".json", ".csv"]:
                remember(path)
    data_protocol = ROOT / "artifacts/step09/data/protocol.json"
    remember(data_protocol)
    remember(ROOT / "world_model/step09_data.py", read(data_protocol)["collector_sha256"])
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    packages = {}
    for name in ["numpy", "gymnasium", "pygame-ce", "noise", "torch", "matplotlib", "pandas"]:
        packages[name] = importlib.metadata.version(name)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "environment_observed.json", dict(python=sys.version, executable=sys.executable, packages=packages,
          git_head=revision, git_status_short=status, source_snapshot="source_snapshot.zip",
          limitation="Observed runtime, not a validated clean-install lockfile. Existing venv reuses external base/user packages."))
    (output / "requirements-observed.txt").write_text(
        "# Observed key packages only; not a complete lockfile or clean-install guarantee.\n" +
        "# HighwayEnv source is supplied by this repository, not installed from a version pin here.\n" +
        "\n".join(f"{name}=={value}" for name, value in packages.items()) + "\n", encoding="utf-8")
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            archive.write(path, path.relative_to(ROOT).as_posix())
    (output / "reproduce.ps1").write_text(reproduction_script(), encoding="utf-8-sig")
    plot_tradeoff(pred, output / "prediction_tradeoff.png")
    names = ["original", "narrow", "expanded"]
    table = ["| 模型 | 原域一步位置/m | 新域一步位置/m | 原域一步速度/(m/s) | 新域一步速度/(m/s) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    rollout_table = ["| 模型 | 原域1秒终点位置/m | 新域1秒终点位置/m |", "| --- | ---: | ---: |"]
    for name in names:
        old = metric(pred, "one_step", name, "original_validation")
        new = metric(pred, "one_step", name, "new_validation")
        table.append(f"| {name} | {old['mean_position_error_m']:.6f} | {new['mean_position_error_m']:.6f} | {old['mean_velocity_error_mps']:.6f} | {new['mean_velocity_error_mps']:.6f} |")
        a = metric(pred, "rollout", name, "original_validation", 5)
        b = metric(pred, "rollout", name, "new_validation", 5)
        rollout_table.append(f"| {name} | {a['mean_position_error_m']:.6f} | {b['mean_position_error_m']:.6f} |")
    closed = ["| 场景 | physics | original | narrow | expanded |", "| --- | --- | --- | --- | --- |"]
    for case in ["S0", "S1", "S2", "S3"]:
        values = []
        for variant in ["physics", "original", "narrow", "expanded"]:
            row = next(r for r in loop["episodes"] if r["case"] == case and r["variant"] == variant)
            values.append(f"{row['outcome']}，{row['seconds']:.1f}s")
        closed.append("| " + " | ".join([case, *values]) + " |")
    counts = "，".join(f"{name} {loop['totals'][name]['completed']}/{loop['totals'][name]['runs']}" for name in ["physics", *names])
    report = "\n\n".join([
        "# 动作条件自车动力学模型与采样式MPC：开发实验报告",
        "## 研究问题与项目边界",
        "在HighwayEnv直线双车道场景中，用特权自车运动学状态与动作学习0.2秒动力学，将学习模型接入采样式MPC，研究训练覆盖、递归预测和实际驾驶之间的关系。模型输出状态增量，不是基于图像的生成世界模型，也不建模全场景交互或背景车辆策略。",
        "## 实现与对照设计",
        "输入[vx,vy,cos_h,sin_h,u_accel,u_steer]，输出[dx,dy,dvx,dvy,dcos_h,dsin_h]；MLP为6→32→32→6，1478个参数。Adam、CPU、学习率0.001、300次full-batch更新、训练seed=0。X/Y统计量只由训练集计算，验证集选择检查点。",
        "original用63条训练转移和25条验证转移。narrow与expanded均保留原63条训练转移，各加375条，共438条；共同验证集为原25条加新增180条，共205条。按episode划分，未读取原测试episode。narrow在原范围附近补采，expanded联合扩展初始速度、纵向和转向动作。两组各自重新计算训练统计量；这不是对速度、动作与损失加权分别隔离的消融。original检查点选择协议不同，只作为历史参照。",
        "## 共同条件下的一步预测",
        "\n".join(table),
        "expanded相对narrow在新增验证域的位置、速度、朝向误差均改善，在原验证域则均退化。标准化损失因各组目标尺度不同，不能直接跨组比较。全部205条的平均会受到原/新域25:180比例影响，因此分域报告。",
        "![原域与新域的预测权衡](prediction_tradeoff.png)",
        "## 自由递归预测",
        "\n".join(rollout_table),
        "每条窗口只在起点读取真实状态，后续输入为自己的预测；未来动作来自同一记录序列。H=1、3、5使用同一组起点，原域21个窗口、新域36个窗口。新采集轨迹只有1秒，本轮离线多步比较没有覆盖MPC完整2秒时域。窗口数不等于独立episode数，原域窗口有重叠。",
        "## 固定规划配置的闭环评测",
        "S0/S1分别为前车18m/s、初始中心距35/20m；S2/S3为前车12m/s、初始中心距35/20m。自车初速与目标速度均25m/s。每步0.2秒，时域10步、64条候选，最多8秒、seed=0。权重、动作范围、他车匀速预测与近似碰撞代价固定，只替换自车预测器。首轮候选相同，动作分歧后不保证后续候选相同。",
        "\n".join(closed),
        f"完成数：{counts}。这里completed定义为到达时限且无记录的自车碰撞或驶出道路，不要求始终保持目标车道。四场景是开发场景，不能将计数解释为真实自动驾驶安全率。",
        "narrow和expanded均完成S2，因此不能把旧模型在S2的失败修复直接归因于扩展覆盖；本轮扩展组没有获得额外完成次数。这不能证明覆盖对行为没有影响。S1中narrow/expanded最大横向偏移约4.023/0.960米，S2中约3.011/3.116米；完成标签相同不代表车道保持相同。当前lane项是软代价，并非硬性车道约束。",
        "最小中心距离不是保险杠净间距；横向错开时中心距小于车长也不必碰撞。闭环预测误差来自不同实际状态/动作，不能替代同输入精度对照。高平均速度或晚一点碰撞不能单独代表更好的驾驶。",
        "## 证据、假设与未解决问题",
        "已观察：新增域离线预测改善、原域退化；两组闭环完成数相同；S3所有控制器仍失败；相同完成标签下存在明显轨迹差异。待检验：原域退化的机制、不同训练seed的稳定性、S3候选/目标/场景可行性的贡献，以及明确车道内跟车约束后的变化。",
        "尚未完成：独立预先固定的保留场景测试、多训练seed、完整2秒新域离线验证、全场景交互模型、视觉输入、真实车辆与交通规则评测。不能宣称发现了唯一碰撞原因、普遍提升安全率或完成视觉世界模型。",
        "## 可复现性与来源",
        f"Git HEAD：`{revision}`。当前工作树状态、解释器及关键依赖版本见environment_observed.json；源码快照包含未提交课程代码和仿真源码。manifest.json记录原数据、检查点、scalers、执行日志、比较结果和源码哈希。它核对当前工作区与归档的一致性，不是签名认证。数据与模型仍保留在仓库原路径，不包含在源码ZIP中。",
        "原始结果：[离线比较](../../step09/prediction_comparison/metrics.json)、[闭环比较](../../step09/closed_loop_comparison/metrics.json)、[失败上下文](../../step09/closed_loop_comparison/failure_examples.json)。哈希清单提供逐文件追溯。",
        "reproduce.ps1列出从重新采集到两种比较的计算命令，生成器不会自动执行它。当前只验证了已有环境中的归档核对，尚未执行此完整复现脚本，也未验证全新机器安装。requirements-observed.txt仅记录关键包，现有venv复用外部基础/用户包，不能当作完整依赖锁。跨环境比较应检查数值与行为，路径、计时和文件哈希不要求相同。",
        "## 可用于介绍项目的表述",
        "基于HighwayEnv实现动作条件自车动力学MLP与采样式MPC，建立episode级数据划分、训练集归一化、物理基线、自由递归预测及配对闭环评测；通过等样本量覆盖实验，观察到新域预测改善与原域退化，并识别离线精度、完成计数和车道保持指标之间的差异。结论限于小型开发场景与单训练seed。",
        "这描述的是代码和实验已完成的内容；个人是否能独立解释和重写各模块，需要另外验证。", ""])
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    for folder, files in [(pred_folder, ["one_step_summary.csv", "rollout_summary.csv"]),
                          (loop_folder, ["episodes.csv"])]:
        for filename in files:
            target = "closed_loop_episodes.csv" if filename == "episodes.csv" else filename
            (output / target).write_bytes((folder / filename).read_bytes())
    # Ensure nothing changed while the snapshot/report was written.
    for relative, expected in evidence.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Evidence changed during archiving: {relative}")
    outputs = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
    write(output / "manifest.json", dict(schema_version=1, git_head=revision,
          evidence_hashes=evidence, output_hashes=outputs,
          source_snapshot_files=len(source_files), training_or_simulation_performed=False,
          fresh_reproduction_script_executed=False, test_payloads_loaded=False))
    verify(output)
    print("Report:", output / "REPORT.md")
    print("No training/simulation or publication. Fresh reproduction script saved, not executed.")


if __name__ == "__main__":
    main()
