# V8 · 销售预测与经营风险

[离线看板](results/index.html) · [四图摘要](results/V8.pdf) · [分年误差](results/september.csv) · [成本区间](results/costs.csv) · [全渠道压力测试](results/mixed.csv)

正式结果为 results 顶层的[附件5](results/附件5_预测结果.csv)、[附件6](results/附件6_区间结果.csv)、[附件7](results/附件7_配置方案.csv)。results/V7 保存从七份附件重建的对照，含前两问的数据审计、多源实验、原始图集及营销证据。不要混用两版附件。

## 复现

保留同级 V7 目录。Python 3.12、Noto Sans CJK JP 字体，项目依赖沿用 V7。在 V8 下执行

    python -m pip install -r ../V7/requirements.txt
    python run.py --out rebuilt
    python verify.py rebuilt
    node check_viewer.js rebuilt/index.html

输出路径必须尚不存在。最后一条可选，用 Node.js 检查六套配置与六种反转数量。仅核验证据包可运行 python verify.py。完整重建使用 V7 代码、配置、七份原始附件及校验清单，先在临时目录重新训练并核对基线，再运行 V8。无需预先计算的预测。可用 --data 指定同名原始附件目录。保持 Python 断言开启。数值库和字体差异可能影响复现。

## 预测与证据

- 1994 年 1 月至 1998 年 3 月共 51 个预测起点，五步、三个品类，窗口重叠。常规月份取 V7 与男装 XGBoost、女装 anchored、珠宝 staff 的几何平均，9 月统一引入 media。基模型按时间前缀拟合。分支及权重经过历史比较，仍需未见数据验证。
- sMAPE 从 13.6692% 降至 13.5282%，略高于 V4 的事后参照 13.4904%。最近 15 个起点从 12.8254% 到 12.8208%。9 月从 36.8120% 到 36.5812%，1994 和 1996 年同期退步。downside.csv 将各年 9 月实际与预测比的中位数截顶至 1，回放下行情景。事后 mail 值仅作诊断。
- 80% 单项区间沿用 V7，95% 使用新预测残差。coverage_trial 和 bands_trial 保存切换前试验。95% 单项覆盖 98.81%，原联合带命中 23/28。历史筛选投影带 28/28 不代表未来保证。80% 宽度的归一化分母保持 V7 口径。
- sensitivity.csv 对当期和提前一期各 15 个检验分别按正态近似及 Benjamini–Hochberg 校正。5% 下分别有 10 项和 0 项通过。仍可能受共同趋势、反向因果及遗漏变量影响，需随机实验及未来销量验证。

## 经营决策

- 在 V7 平衡配置附近为五项资源增补 ±120、±2、±1、±500、±1 档位，限历史范围内部 1% 至 99%。保留预算、容量及整数约束。基于 624 个模拟样本最大化平均销售增量，按最差 5% 均值追加线性约束。每个反转组合对同一渠道三个品类一起改符号，分别考虑当期及滞后一期，共 64 种。没有给这些压力情景赋予真实概率。
- frontier.csv 和 mixed.csv 的 balanced、safe、growth、expected 均为旧配置在 V8 下的重估。protected 对应提交的 balanced.csv，guard 是高保护备选。高保护单反转底线 95%，模拟均值和尾部收益均低于推荐配置。V8 扩展档位的纯期望方案见 expected.csv 及 tradeoff.csv。
- costs.csv 逐项改变单价，单位为每单位资源的销售额等价成本。平衡方案按同一风险约束寻找更节省资源的竞争配置，迭代求首次平局点。纯期望方案利用可分离性枚举并用 MILP 核验。single.csv 仅改变一种资源，其余固定历史参考配置。最优性限于规定网格、响应假设与求解容差，销售增量不等于净利润。
