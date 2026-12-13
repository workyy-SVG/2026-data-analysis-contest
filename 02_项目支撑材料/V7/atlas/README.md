# V7 零售经营实验室

解压整个目录后打开 [index.html](index.html)，或阅读 [12 页图集](V7-Atlas.pdf)。看板内嵌 Plotly.js，交互无需外网。打开图集页需要同目录 PNG。若浏览器限制本地文件，在本目录执行 `python -m http.server 8080 --bind 127.0.0.1` 并访问 http://127.0.0.1:8080 。三维交互需 WebGL，打印建议用 PDF 或 SVG。

| 题目 | 文件 | 读图提示 |
|---|---|---|
| 1 | flow、forest | 404 条清洗后反馈按年份和品类分流。营销区间为当期关联估计，不能直接视为因果效应 |
| 2 | terrain、rain、shap、calendar | 51 个重叠预测起点，每个含五步和三类。日历按目标月聚合，地形按起点和步长聚合 |
| 3 | fan、coverage | 扇形采用附件 6 的 80% 和 95% 单项区间。联合统计带命中 23/28，历史投影 28/28 不保证未来覆盖 |
| 4 | frontier、response、parallel、waterfall | 三维取舍、8 月当期响应、相对调整、平衡方案分项增量。增量未扣成本 |

### 数据与边界

- 仅使用 V7。三维决策空间将保守、平衡、进取、纯期望四套配置按资源列重组，逐列去重并检查资源总量与电话服务容量。768 个候选和 52 个候选内非支配点详见 candidates.csv。没有对全部候选强制原方案的 96% 保护线。调整幅度是 25 个资源月相对参考值的平均绝对偏离，单位为百分数。
- 模拟器与 V7 的 52 条销售路径、2 种滞后和 6 种渠道设定一致。尾部取最差 5% 的均值，边界样本按比例计入。最低月比按基准销量下两种滞后及渠道失效测试计算。9 月压力选项仅改变图中虚线，默认使用 V7 合成冲击比例，其他百分比为假设。滑块试算不替代正式配置。
- SHAP 解释 LightGBM 基学习器的对数残差。使用原训练函数逐起点拟合，核对预测存档及原生 TreeSHAP 加总。tree.npy 前 15 列为贡献，第 16 列为偏置，之后为原特征。行按训练月数、步长、男装/女装/珠宝排列。特征顺序见 build.py 中 features。着色在各特征内部比较。雨云图核密度按各行峰值缩放。
- 所有单图包含 3840×2160 PNG 和 SVG。terrain、response、frontier 另有 7680×4320 PNG。压缩包中的校验文件用于检查交付版。

### 复现

在仓库 V7/atlas 中执行，保留上级 data、results、raw、config 和 release.sha256。使用 Python 3.12、V7 依赖、Plotly 7.2.0 和 Noto Sans CJK JP 字体。

    python -m pip install -r ../requirements.txt plotly==7.2.0
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python build.py
    python verify.py

浏览器测试另需 Playwright 与 /usr/bin/chromium，执行 python test_view.py。测试只通过本机环回地址访问页面。重绘不会改变上级目录的模型及提交附件。PDF 和 SVG 的时间戳、标识符可能随环境变化。
