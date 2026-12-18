# 实验 7 · 计数、视图选择与跨区域位置

沿用 E6 的冻结模型和全量样本顺序。一次分片推理共用 1280 全图、CenterNet 和多窗结果。只测回答质量。每个进程独立写出一个分片，汇总时先验收再计算配对差和按图片聚类的 95% bootstrap 区间。

## 实施与验收顺序

1. 在 `tests/test_resolution7.py` 构造计数、错配、标签隔离和分片破损测试。使用微型 Qwen 跑实际多图前向。
2. 在 `scripts/resolution_locators.py` 复用同一张热图返回阈值前后四峰及其概率。在 `scripts/resolution7.py` 定义输入干预，在 `scripts/resolution_probe.py` 接入多卡分片。
3. 在 `scripts/resolution7_router.py` 实现按图片交叉拟合，在 `scripts/ablation/check_resolution7.py` 检查各组输入、输出和统计口径。在 `scripts/ablation/resolution7.sh` 接入原有归档和 smoke/full 流程。
4. 运行 `python -m pytest -q tests/test_resolution*.py tests/test_intrinsic*.py`、仓库测试与启动器检查。真实权重由集群运行。

## 7A · 计数捷径

在计数题上比较全图、只加 K 或坐标文本、无提示多窗、编号空白窗、同尺寸随机背景窗、编号真实窗、带坐标的空白和真实窗。固定四窗采用同一热图关闭相对阈值后的前四个 NMS 峰。比较固定四窗的真实与空白内容，防止填充暴露原始 K。背景要求避开所有标注目标，记录不可行样本。数值从正确选项解析，仅用于事后分析。

## 7B · 无答案视图选择

重新采集 E6B 的六种输入，分开记录不含答案的提示前向信号与评估标签。仅看 1280 全图的概率、熵、前两名差距、内部表示，以及允许使用检测器信息或全部候选结果的策略分别评估。按图片分五折，标准化、拟合和固定候选选择仅使用训练折。冻结超参数。事后最优值只作参考。VisCoT 仅用首个预测 token 提取置信度与一致性。

## 7C · 空间对应

相对位置题同时评估 CN 与确定性打乱顺序的 GT 窗口。除文本坐标外，比较编号、颜色、离散网格、全图对齐 M-RoPE 与混合 M-RoPE。固定图像顺序，比较正确、循环错配和无提示，并报告相对单图的净增益和 E5 未见图子集。

## 在集群上运行

使用已分配四卡的 fastvlm 环境。先在仓库更新 main，再用同一条命令依次运行 smoke 和 full。每次会创建新目录。smoke 选 4 道计数、4 道空间关系和 8 道 VisCoT，只验证执行。full 沿用 E6A 的 1,212 道 SA-1B HD 和 400 道 VisCoT，包含 624 道计数和 281 道空间关系。无需 E5/E6 日志，也不运行测速。

```bash
cd ~/ml-fastvlm &&
git switch main &&
git pull --ff-only origin main &&
unset RUN_ID &&
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=1 bash scripts/ablation/resolution7.sh &&
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=0 bash scripts/ablation/resolution7.sh
```

只有在调度器实际分配更多卡后才扩展两处 `CUDA_VISIBLE_DEVICES` 和 `EVAL_NPROC`。例如 6 卡用 `0,1,2,3,4,5` 和 `6`。虚拟设备列表中的 Pending 数量不能作为已分配数量。任务失败时从输出中的本次 `worker.log` 排查。旧的 last 指针只标识最近一次成功验收的目录。

自动验收分别打印 `PASS smoke: 7ABC`、`PASS full: 7ABC`。全量归档在 `$A/resolution7_v1/<run>`。本地运行目录包含各 rank 的 JSON、`summary.txt` 和逐题路由记录 `decisions.json`。后者保存图片摘要、题目索引、折号与各策略选择，便于审查同图隔离。若临时目录已清理，将下方 D7 指向归档目录。

```bash
cd ~/ml-fastvlm &&
D7=$(cat /tmp/ablation/resolution7.last) &&
python scripts/ablation/check_resolution7.py "$D7" --expect full --brief
```

单独查看某一组时追加 `--part a`、`--part b` 或 `--part c`。重算只需 CPU。省略 `--brief` 可查看详细对照。区间均按图片聚类重采样 2,000 次。正收益表示准确率提高或交叉熵下降。多重比较未经校正。

## 阅读结果

### 7A

- `k-only` 和 `boxes-only` 均保留全图，分别只追加预测数量、预测框列表。K 来自峰值相对阈值 0.25。报告 K 和答案数值的 Pearson 相关、相等比例和交叉频数。K 最多为 4，偏差和截断会影响相关性。
- `real-id` 分别与 `blank-id`、`background-id` 比较。后者只在全部窗口均可放置时进入配对统计。背景仅保证与给定标注框无几何交集。灰窗和背景窗都使用与真实窗相同的局部网格、编号和数量。
- 重点看 `1280/multi-xy` 对 `blank-xy`、`fixed4-xy` 对 `fixed4-blank`。固定四窗会改变低置信候选和单窗分辨率，不能把它相对自然 K 的差值全部归为数量先验。单列 K 小于 4 的题。除 MC 外，详细报告同时给出 CE、选项内 CE、正确选项相对最强干扰项的 margin。

### 7B

- 分数据集训练六输出岭回归，预测答对指示值或负逐题 CE。按规范化图片路径的 SHA-256 分组，随机种子 7，各折训练集内标准化，正则系数为 0.05 乘训练样本数。图片路径别名不会自动去重。问题类型、GT、参考答案长度及监督评分均不作为特征。
- `pre-global` 使用 1280 全图的最高概率、熵、最高与次高 logit 差，以及末层图像 token 均值和最后一个提示 token 各池化到 32 维的表示。SA 仅比较选项，VisCoT 比较首 token 全词表。多 token 答案另做教师强制评分。`pre-detector` 使用预测峰概率、K、面积、包围框和重叠等信息。`pre-global+detector` 合并两类。检测器依赖初始全图和问题。
- `post-all` 额外使用六个候选的预测统计和两两首选一致性。比较多数投票、最高置信度和只看一致性的策略。开放问答首 token 一致性只代表答案开头。
- 主要看各策略相对 `train-best` 的折外增益。该基线在每个训练折选择一种固定视图。`oracle` 读取参考答案，仅提供上限。区间固定折外决策，未覆盖重训方差。E6B 前 400 题另报，使用扩展样本中按图隔离的折外决策。不能直接把 6B 的 69.50% 当作扩展样本的上限。
- 这是离线可学习性实验。所有候选均已计算，未改在线服务，也未测试效率。

### 7C

- `number` 在全图和局部图画同号框，`color` 使用同色边框。交换时只改局部标记。标记本身可能遮挡目标，因此同时比较未标记图和单图。`grid` 使用 16×16 的中心点离散网格。
- `global` 把局部 LM 网格的每个单元中心投影到全图网格，保留连续位置并裁到有效范围。`hybrid` 将投影位置和原生局部位置等权平均。只覆盖局部图 M-RoPE 的 H/W 两轴，时间轴、全图、文本与序列顺序不变。这里测试冻结模型上的位置干预，没有训练新的位置模块。
- 主指标为全体关系题上 CN 正确对应相对 Single 的 MC 增益，含单窗。错配分析仅限至少两个、坐标量化后互异的窗口，网格还排除同格碰撞。GT 只用于诊断。新增图片剔除前 400 题出现过的图片。若只超过错配但未超过无提示或全图，仍可能是错误位置干扰。
