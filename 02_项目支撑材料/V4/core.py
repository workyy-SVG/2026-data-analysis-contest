"""重跑 A 题分析。参数为含原始附件 1 至 7 的目录。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CATS = ["men", "women", "jewel"]
INPUTS = ["mail", "page", "phone", "print", "service"]


def check_outputs(data):
    paths = [ROOT / "forecast/附件5_预测结果.csv",
             ROOT / "forecast/附件6_区间结果.csv",
             ROOT / "allocation/附件7_配置方案.csv"]
    frames = []
    for i, path in enumerate(paths, 5):
        actual = pd.read_csv(path)
        template = pd.read_csv(next(data.glob(f"附件{i}_*.csv")))
        assert list(actual.columns) == list(template.columns)
        assert actual.DATE_.equals(template.DATE_)
        assert np.isfinite(actual.iloc[:, 1:].to_numpy(dtype=float)).all()
        frames.append(actual)
    point, interval, plan = frames
    for c in CATS:
        cols = [interval[f"{c}_lo95"], interval[f"{c}_lo80"], point[c],
                interval[f"{c}_hi80"], interval[f"{c}_hi95"]]
        assert all((a <= b).all() for a, b in zip(cols, cols[1:]))
    hist = pd.read_excel(next(data.glob("附件1_*.xlsx")), sheet_name="MonthlyData").dropna()
    for c in INPUTS:
        assert plan[c].between(hist[c].min(), hist[c].max()).all()
    for c in ["mail", "page", "phone", "service"]:
        assert (plan[c] == np.round(plan[c])).all()
    ref = hist[hist.DATE_.isin(point.DATE_.str.replace("1998", "1997"))]
    assert len(ref) == 5
    for c in ["mail", "print"]:
        assert plan[c].sum() <= ref[c].sum() + 1e-7
    for path in paths:
        shutil.copyfile(path, ROOT / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="含原始赛题附件的文件夹")
    data = parser.parse_args().data.resolve()
    for i in range(1, 8):
        if len(list(data.glob(f"附件{i}_*"))) != 1:
            parser.error(f"原始数据目录应包含唯一的附件{i}：{data}")
    env = dict(os.environ, A_CONTEST_DATA=str(data), PYTHONUTF8="1",
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    steps = [("audit/audit.py", "--data", str(data)), ("response/influence.py",),
             ("audit/anomalies.py",), ("forecast/forecast.py", str(data)),
             ("forecast/simultaneous.py",), ("experiment.py", str(data)), ("allocation/allocate.py",)]
    for script, *args in steps:
        print(f"运行 {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / script), *args],
                       env=env, cwd=ROOT, check=True)
    check_outputs(data)
    print("附件 5 至 7 已重建并通过校验，文件位于本程序所在目录。")


if __name__ == "__main__":
    main()
