# A 题 V10 复现指南

正式输出为 results 顶层的附件 5、6、7。历史对照和中间表在 baseline 中，不作为正式附件。本文比较的是同一轮训练输出，V9 的旧结果不混用。

## 从零运行
Windows x64，Python 3.11.4，微软雅黑，建议解压到较短的本地可写目录。使用独立虚拟环境并在解压后的项目根目录运行：

    python -X utf8 -m venv .venv
    .venv\Scripts\python.exe -X utf8 -m pip install -r requirements.txt
    .venv\Scripts\python.exe -X utf8 run.py --out rebuilt
    .venv\Scripts\python.exe -X utf8 verify.py rebuilt

检查归档结果可执行 python -X utf8 verify.py。目标目录需要事先不存在，不使用 -O。依赖安装需要可用的软件源。已在 Windows 现有环境测试，其他系统、硬件与数学库可能产生训练差异。Linux 绘图需 Noto Sans CJK JP，未经跨系统一致性验证。

## 流程
engine/V7/data 内含赛题原始附件。engine/V7/config 是资源档位与历史对照配置，不含未来销售。V8/run.py 在临时目录依次重训、回测和优化，V7 同一组情景下重算历史策略对照。V8 的 slice_deltas.csv 如实记录各切片差值。decision.py 求解正式方案和成本区间，research.py 比较单源、版本与区间，robust.py 输出压力试验、模型切片并逐条核算历史误差。atlas/build.py 生成图集和离线网页。verify.py 核对原始数据和三份正式文件的 SHA-256（文本统一 LF）、预算与边际最优性等。锁文件只用于验收，没有向训练提供结果。若出现 release mismatch 请核实运行环境，勿更换锁文件掩盖差异。

## 结果查阅
直接打开 results/atlas/index.html。网页及同目录图形需一起保留。决策摘要中的 95% 为示例门槛，正式解追求平均销售，经营偏好另选。9 月压力虚线只改变单月显示，不改变 624 个情景的汇总。stress_v10.csv 包含四方案与六种假设；ramp 和 mail_cap 为截断试验，未重新优化。所有收益未扣成本，不代表因果增量。
