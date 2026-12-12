A 题计算程序与结果

一、重跑方法

将本包解压到一个可写目录，另行准备赛题原始附件 1—7。请把七份原始文件放在同一文件夹内，保留原文件名。运行结果将写入解压目录和其中四个分析子目录。再次运行会更新这些派生结果。

经验证的环境为 Python 3.12.14、NumPy 2.3.5、pandas 3.0.1、openpyxl 3.1.5。进入解压目录后，在已有依赖的环境中直接运行第二条命令；在新环境中先运行第一条命令。

  python -m pip install -r requirements.txt
  python run_all.py "../2026年A题"

可将示例中的相对路径换成原始附件所在文件夹的绝对路径。运行不需要访问网络。最终校验逐项核对模板表头、月份、区间顺序、资源单月范围、人数与线路等的整数性和两项投入的五个月总量上限。

二、结果位置

根目录的附件5_预测结果.csv、附件6_区间结果.csv、附件7_配置方案.csv依次为点预测、80%与95%预测区间、推荐的稳健配置。它们分别与 forecast、allocation 子目录中的对应文件一致。零营销成本下的名义期望最优配置另列在 allocation/nominal.csv。

audit/audit.json 给出清洗计数与影响区间。features.csv为逐月、逐品类的可得信号，ablation.csv为三源消融总表，ablation_predictions.csv保留逐原点误差。anomalies.csv是正文使用的异常品类月对照表，活动与反馈均与品类匹配。

response/components.csv 为分解结果，response.csv含同期与滞后规格的弹性及区间，summary.json记录跨品类检验与共线性诊断，delete_sep97.csv记录剔除1997年9月的复估结果。year_out.csv 记录按整年逐一剔除的响应系数。

forecast/all_oof.csv 保留14种候选及参数设置的全部样本外预测，interval_oof.csv含逐原点区间和命中标记，model*.csv、interval*.csv及其他汇总文件支持论文图表复核。equal 为共享月份权重、两条趋势等权组合的主模型，shared 为阈值3.5的对照模型，previous 为历史选模策略。weights.csv 是截至1998年7月的末轮权重，sensitivity.csv 在 allocation 目录给出删年压力测试。

allocation/reference.csv、nominal.csv 与附件7分别为上年同期配置、名义配置和稳健配置。totals.csv列逐月模拟销售额，single.csv列单项可行增量及临界成本，risk.csv列两种响应规格的收益与尾部风险，local20.csv列单月调整幅度限制下的方案，marginal_plus.csv与marginal_minus.csv列基准处的单位增减收益。

三、运行顺序

run_all.py 按顺序运行清洗与消融、分解及弹性估计、异常月核查、滚动预测和配置优化。response/influence.py 导入同目录 model.py 并完成两者的计算。与时间区块重抽有关的程序固定种子20261211。提交表保留到小数点后两位，中间统计保留未舍入数值，配置程序使用已导出的预测口径。
