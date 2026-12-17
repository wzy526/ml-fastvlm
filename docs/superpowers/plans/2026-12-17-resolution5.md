# 实验 5 · 提高全图分辨率后，补充原图局部还值得吗？

## 实现与验证计划

1. 在 `tests/test_resolution5.py` 检查同窗配对、像素来源、真实 token、跨预算差分、首 token 计时和无效分片。用微型 Qwen 对照实验 2 的单图与双图分数。
2. 在 `scripts/resolution5.py` 实现 LR 扫描。复用实验 2 的提示和评分，实验 3 的 CenterNet 预测头。在 `scripts/ablation/check_resolution5.py` 计算同题差值及按图片聚类的 95% bootstrap 区间。
3. 接入 `scripts/ablation/resolution5.sh`，分别检查单进程、多进程分片、独立的 smoke / full 指针和归档。运行 `python -m pytest -q tests/test_resolution*.py` 和项目测试，再在集群上跑 smoke 与 full。

## 5A · LR 预算和局部细节

沿用实验 2–4 的冻结检查点、SA-1B HD 和 VisCoT 顺序。每个数据集 smoke 8 题，full 400 题。B 是首图视觉 token **上限**，依次为 320、640、1280、2560。每题每档有 6 个基础条件，加上 5B 的 6 个位置和多窗口条件共 12 个。

- `single` 只看 B 预算的全图。`global` 把全图上限提高到 B + 400。由于纵横比、网格取整和原图尺寸限制，报告实际 token 数，两者仅在预算上限上与相应对照匹配。
- `gt-lr` 和 `gt-hr` 固定可见标注的紧外接矩形。前者从本档 LR 取像素，后者从原图取像素。GT 是诊断参考。
- `cn-lr` 和 `cn-hr` 每档根据当前 LR 图与问题重新计算 CenterNet 合并窗口，两个来源共用同一窗口。预测时不读取答案、GT 或高清像素。头沿用实验 3 的权重，没有为新分辨率重新训练。跨档 CN 收益包含定位变化。

主要看 HR 相对 single 的总收益、HR 相对同窗 LR 的细节收益、HR 相对 global 的等上限收益。双图仍重复问题并加入放大提示。配对比较各档相对 640 的收益差，正数表示该档收益更大。严格子集要求各档首图宽高逐级严格增加且原图两轴都比最高档大。区间跨零不能证明等效。

## 5B · 独立窗口能否利用原图位置？

实验 2–4 只把窗口用于取图，没有把窗口相对首张全图的位置传给回答模型。在 5B 中保留全图和问题，裁剪仍使用原生局部 M-RoPE，坐标组给每张局部图前加一段文本，说明左上角为原点，`[left,top,right,bottom]` 按全图宽高分别归一化到 0–1000。各数值补齐至四位。只提供被实际裁下的预测窗口边界，不提供 GT、实体名或正确答案。双图或多图都只在末尾重复一次问题。

| 输入方式 | 无全图坐标 | 真实预测窗坐标 | 负对照 |
|---|---|---|---|
| 合并，1 张局部图 | `cn-hr` | `cn-xy` | — |
| 分开，1–4 张局部图 | `multi` | `multi-xy` | `multi-swap` |

- 每档先按实验 3 的 CenterNet 解码规则取峰，阈值为第一峰的 0.25，最小切比雪夫距离 2 格，最多 4 个。不根据 GT 数量增加窗口。按得分顺序输入，避免人为按左右排序。合并组用这些框的最小外接矩形。每个独立框都会作为单独的 image 输入，保留重叠区域。
- K=1/2/3/4 时每张裁剪的视觉网格（宽×高）分别为 20×20、14×14、12×11、10×10，总计 400、392、396、400。比较的是相同上限下的实际方案。拆分还会改变背景、缩放、宽高比和图像分隔符数量，不能把拆分效果全归因于窗口个数。
- `multi-lr` 和 `multi-xy-lr` 从本档 LR 取完全相同的窗口。`multi-swap` 保留原图裁剪及顺序，将坐标循环左移一位。它与 `multi-xy` 的坐标集合和提示 token 数相同。只有一个框时交换没有作用。报告全体、至少两个不同坐标的子集，以及 SA-1B 的 `relpos`、`count` 分层。每档可产生不同数量的有效窗口，跨档优先比较全体固定题目。
- 先看 `multi-xy` 相对 `multi` 和 `multi-swap` 是否都改善，再看 `multi-xy` 相对 `cn-xy` 与 `single` 有无净收益。交互是多窗的坐标增益减去单窗的坐标增益。若仅优于错误坐标，有可能只是错误位置造成干扰。左右关系题是跨区域推理的一个子集，不能外推到所有关系任务。本实验没有修改视觉位置嵌入。

## 5C · 首 token 耗时与质量

单请求、batch 1，从内存中的已解码 RGB 图和文本开始，计入 LR 缩放、实际需要的 CenterNet 前向、框解码、裁图、提示与坐标处理、搬运、视觉编码、语言模型预填充和第一个贪心 token 回到主机。计时前后 CUDA 同步。排除模型加载、读盘、原图解码、后续逐 token 生成和离线打分。GT 几何直接给定，其耗时只能作参考。CN 计入一次独立定位前向，没有计算无关的中性提示或相对注意力，也没有和回答阶段共享 KV 或图像特征。

- 每卡每个数据集先完整预热一轮。每个数据集 smoke 前 8 题测 1 次，full 前 64 题各测 3 次，随机打乱预算和方法的执行顺序，先取每题中位数，再报跨题均值、P50、P90 及相对 single 的平均毫秒差。主比较建议用一张空闲 GPU。多卡按题切分，不能把结果当成多卡请求吞吐。
- 测速覆盖 single、global、gt-lr、gt-hr、cn-hr、cn-xy、multi 和 multi-xy。其余为质量对照。测速不输入参考答案，质量评估使用全部题的 teacher forcing。表中 visual / prompt 是最终回答提示的视觉 token 数 / 总 token 数，独立定位前向的成本已经包含在 TTFT 里。
- 在 8 个单图上限中找距预测裁剪方案 P50 最近者，打印实际时间比。超出 ±10% 标为 `UNMATCHED`，不能宣称等时。多重分层比较按探索性证据解读，样本少时优先看配对区间和纠错、退化题数。

## 集群运行与验收

以下命令适用于原有 fastvlm 集群环境。先在仓库根目录快进到最新 main，再用同一张空闲卡运行。脚本会自动检查分片并保存完整的 `summary.txt`。shell 中先前的 `RUN_ID` 会导致目录重名，运行前清除。

```bash
cd ~/ml-fastvlm &&
git fetch origin main &&
git switch main &&
git merge --ff-only origin/main &&
unset RUN_ID &&
CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 SMOKE=1 bash scripts/ablation/resolution5.sh &&
python scripts/ablation/check_resolution5.py "$(cat /tmp/ablation/resolution5.smoke.last)" --expect smoke --brief
```

确认末尾为 `PASS smoke: 5` 后执行 full。

```bash
cd ~/ml-fastvlm &&
unset RUN_ID &&
CUDA_VISIBLE_DEVICES=0 EVAL_NPROC=1 SMOKE=0 bash scripts/ablation/resolution5.sh &&
D5=$(cat /tmp/ablation/resolution5.last) &&
python scripts/ablation/check_resolution5.py "$D5" --expect full --brief &&
echo "$D5/summary.txt"
```

`PASS full: 5` 表示两个数据集、分片、预算、坐标和计时数据通过一致性校验。对比收益应查看实际指标与区间。仅在成功后更新对应指针。默认日志在 `/tmp/ablation/resolution5_v1/<run>/worker.log`，full 的结果与摘要会归档至 `$A/resolution5_v1/<run>`。如集群没有本地 main，先用 `git fetch origin`，再用 `git switch --track origin/main` 建立本地跟踪分支。
