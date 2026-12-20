# 实验 8 · 计数先验与原图细节

只评估冻结模型的回答质量。沿用 E7 的图片分组、1280 全图上限、四峰解码、坐标文本和每窗 10×10 视觉 token。每道题只定位一次，所有答案只用于评分。正增益表示 MC 提高或 CE 降低。

## 实施与验收

1. 用 `tests/test_resolution8.py` 覆盖选项顺序、原数据错位、同图泄漏和不均衡计数。在 `scripts/ablation/check_resolution8a.py` 验收 E7，按源索引和图片、目标、答案回查原始选项。报告 2、3、4、5+ 四组、按精确答案宏平均和选项先验。
2. 在 `scripts/resolution8.py` 实现五组输入和留出样本。在 `scripts/resolution_probe.py` 接入分片。用不同颜色的像素源和微型 Qwen 验证真实图像路径、同源退化和多 token 评分。
3. 在 `scripts/ablation/check_resolution8b.py` 校验协议、输入、四窗预算、留出隔离和分片。扩展 `tests/test_resolution_launch.py`，接入原有启动、归档和成功指针。跑 CPU 回归及模拟多卡，真实权重留给集群。

## 判读

8A 的主对照为真实四窗对灰窗及单图。按答案分层检查收益是否集中在 2。E7 原始选项随真值生成，选项字母会打乱。只看选项的规则为有 2 选 2，否则选 A。该规则由 E7 结果启发，不能用作独立验证。另按图片交叉拟合只看选项的频率基线。

8B 的 A 为单图。B 以 LR 全图四象限作为全局补充，C、D、E 分别以 LR、原图、灰色填充同一组 CenterNet 四窗。B 至 E 均追加 400 个视觉 token。主要比较 D−C 的原图细节，C−B 的局部选择与重组，D−E 的视觉内容。B 与 C 同时改变了坐标值。D−A 包含提示与额外 token。另列原图两轴均大于 LR 的子集。无显著差异不能直接证明等效。

主样本与 E7 重叠。全量运行额外检查原评测 JSON 剩余行，沿用 E7 跳过打乱后首行的零基索引，排除首行和所有主样本图片，取每张图至多一道真值为 2 至 5 的计数题。统一候选为 2、3、4、5，按图确定性打乱选项，按四个答案等权评估。保留题数和标签分布，单独报告，缺组不推断四类宏平均。这是同一数据源的小规模留出诊断，不能代替独立外部评测。

## 集群运行

在已分配四卡的 notebook 上运行。沿用调度器的可见设备设置，脚本不扩充设备列表。六卡或八卡仅在实际分配足够时改 `EVAL_NPROC`。虚拟池的 Pending 序号不能用来推断配额。

```bash
cd ~/ml-fastvlm &&
git switch main &&
git pull --ff-only origin main &&
EVAL_NPROC=4 bash scripts/ablation/resolution8.sh
```

入口依次执行 8A、8B smoke 和 8B full。8A 读取 `$L/resolution7.last`，本机没有对应目录时查找 `$A/resolution7_v1/full_*` 下名称排序最后的成功归档。可用 `D7=/path/to/full_run` 指定来源。找不到 E7 时会明确提示，8B 仍会重新计算这三组及相同的计数统计。指定无效目录、数据不匹配、验收失败均会中止。默认 L 为 `/tmp/ablation`，A 为 `$X/ablation`，与 E7 相同。8A 输出位于 `$L/resolution8a_*.txt`。8B 的 full 结果归档至 `$A/resolution8b_v1/<run>`。每次成功才更新对应的 last 指针。

只做 CPU 审计时，在 fastvlm 环境执行以下命令。它需要 E7 的完整分片及原评测 JSON，无需读取图片、模型或 GPU。异地复算时用 `--sa1b_hd` 指定原 JSON，用 `--image_root` 提供当时解析相对路径的根目录。E7 未保存完整问题，校验使用图片路径摘要、目标框、数字答案及已记录的选项预测和正误，无法排除所有干扰项被改动的情况。

```bash
D7=$(cat /tmp/ablation/resolution7.last) &&
python scripts/ablation/check_resolution8a.py "$D7" --expect full --brief
```

仅跑 8B 或重看结果可用以下命令。smoke 为 4 道计数、4 道关系、8 道 VisCoT。full 为 1,212 道 SA-1B HD、400 道 VisCoT，另加可用留出题。第二行仅在第一行验收通过后执行。

```bash
unset RUN_ID &&
EVAL_NPROC=4 SMOKE=1 bash scripts/ablation/resolution8b.sh &&
EVAL_NPROC=4 SMOKE=0 bash scripts/ablation/resolution8b.sh
```

```bash
D8=$(cat /tmp/ablation/resolution8b.last) &&
python scripts/ablation/check_resolution8b.py "$D8" --expect full --brief
```

## 统计口径

- MC 表中各列为百分数，配对差为百分点。VisCoT 用每个答案 token 的平均交叉熵。逐题保留图像摘要、提示长度、坐标、窗口、分数和选择题预测下标。完整报告还给出预测数字分布，检查是否集中猜 2。
- `macro-exact` 对出现过的每个答案数字等权。长尾可能只有几题，需同时看频数。`macro-4bins` 给 2、3、4、5+ 各 25% 权重。无某一组时输出 n/a。原始分数按图片配对 bootstrap 2,000 次，四组等权差在各组内按图片配对重采样。若组内只有一张图或图片跨组，只报宏平均点估计。
- `oof-options` 按图片分五折，只从训练折统计相同无序选项集合下的答案频率。平局按训练折全局数字频率、较小数字依次决定。各样本集独立计算，区间固定折外预测，不含重新拟合方差。留出题的选项集合相同，优先看四组等权结果和样本量。图片隔离基于规范化路径摘要，无法识别改名副本。
- 预先关注 D−C、C−B、D−E。按任务和图像大小的细分仅辅助诊断，未做多重比较校正。原图指文件本身，不保证两轴都高于 LR。
