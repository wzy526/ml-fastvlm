# 实验 6 · 视觉方案互补性和空间对应

本轮只测回答质量。6B 从实验 5 的逐题预测离线分析，6A 独立运行。两者都不发起测速，不做延迟或效率比较。

## 开发与核验顺序

1. 用 `tests/test_resolution6.py` 构造错误互补、并列与负收益样本。在 `scripts/ablation/check_resolution6b.py` 复用 E5 分片验收，分别检验 SA-1B 的答对率与 VisCoT 的答案 CE。
2. 在 `scripts/resolution6.py` 固定 1280 档、预测框和裁剪像素。用微型 Qwen 验证位置干预只改变文本。接入 `scripts/resolution_probe.py`、`scripts/ablation/resolution6a.sh` 和独立验收器 `scripts/ablation/check_resolution6a.py`。
3. 核验新旧协议隔离、分片完整性、错误坐标与单窗对照，运行 `python -m pytest -q tests/test_resolution*.py tests/test_intrinsic*.py`。真实权重和留出数据在集群运行。

## 6B · 每道题任选一种视图，理论上能提高多少？

候选固定为 640、1280、2560 三个单图输入，1280 的 CN 合并原图窗口、多个 LR 窗口加坐标、多个原图窗口加坐标。排除标注窗口和错配提示。分别报告每个固定方法、三个单图任选、增加局部视图和六选一的事后上限。检查每种视图独立挽救的题目以及把原先正确的题答错的情况。对比同样多个窗口时 LR 和原图之间的变化，区分新增像素与额外视图。SA-1B 另按题型汇总。最优选择看过参考答案，只代表这组候选的潜力。

## 6A · 坐标与图像的绑定是否有用？

固定 LR 上限 1280、原图裁剪和 E5 的多窗网格。保留纯全图、无坐标、编号、真坐标、循环错配、随机坐标和独立坐标列表。在标注窗口上重复无坐标、正确坐标和错配。原图裁剪顺序在所有文本条件中固定。GT 顺序独立于名词顺序。超过 4 个目标的题不截取部分标注冒充全部。计数题的 GT 窗口数量泄露答案，不作为定位或计数能力证据。

全量使用实验 1 的 SA-1B HD 1,212 题和 VisCoT 400 题。主要比较在关系题上 XY 对 swap 的配对收益，并分别看原有 400 题和新增图片。对比 GT 与预测框的绑定收益时使用相同题目，排除没有实际错配的条件。按图片聚类 bootstrap，提供 95% 区间。

## 如何解读

**6B 的固定策略和事后上限。** `W/L` 以 1280 单图为基准，分别统计纠正和破坏的题数。VisCoT 用逐题 CE 下降或上升计数。`unique` 只计在六个选项中严格独胜的题，多个方法并列第一时不奖励其中任何一个。`singles` 逐题从三个全图分辨率中取最好成绩。每一行 `+` 都从 `singles` 开始添加候选，行之间不累加。

- `all vs best fixed` 衡量按题选视图相对这一组样本上最好固定方法的潜在收益。区间固定所选方法，未校正事后选择。
- `all vs singles oracle` 衡量任意单图都做不到、需要局部候选才能获得的增益。多选题中，一道题即使被多种方法挽救，也只计算一次。
- `native vs LR, same multi-xy crops` 是全部题目强制更换像素来源时的净收益。`adding native multi-xy` 衡量保留三个单图及 LR 多窗选项，再允许使用同窗原图像素时的事后增益。这两项同时看，可以区分平均收益低和完全没有互补性。

**6A 的对照。** `multi` 无提示，`multi-id` 只给 Region 序号，`multi-xy` 在每张图前标注真实预测窗口坐标，`multi-swap` 循环移动坐标，`multi-random` 给每张图一组不同的随机合法坐标，`multi-list` 在所有局部图之前给出按坐标排序的集合，不提供映射。坐标在 0–1000 之间，原点在左上角。随机位置和标注框排列使用图像路径摘要作种子，同一数据路径下不受 GPU 数量影响。坐标列表、编号和无提示的文本长度可能不同。判断图框对应主要依赖同样的坐标集合和文本长度的 XY 对 swap。

- `CN distinct K>=2` 要求至少两个窗口且取整后的坐标互不相同。单窗仍参与总体质量比较。
- `relpos new images` 只看 E5 前 400 题里从未出现过的图片，以路径摘要判定，前提是两次采用同样的数据及路径。该子集可能与实验 1 重叠。
- `common` 在同一批题上对比标注框和预测框的坐标收益，两个条件的窗口数可能不同。`1:1 centres` 进一步要求恰有两个预测框，各只覆盖一个不同的标注中心。`GT minus CN binding gain` 先逐题算两种 XY 对 swap 收益之差，再按图片重采样。分组比较均为探索性，需结合样本数和区间解读。
- `XY vs swap` 的改善也可能源于错误提示的干扰，同时检查 `XY vs none`、`XY vs ID` 和 `XY vs list`。正收益表示准确率提高或 CE 降低。`PASS` 只代表数据和对照通过验收。

## 集群运行

在原有 fastvlm 环境中执行。6B 直接复用已有 E5 输出，6A 不依赖 E5 文件。若临时目录已清理，6B 可直接将 `D5` 设为此前归档的 `resolution5_v1/<run>` 路径，该目录需有 `mode`、`world` 和原有 `rank-*.json`。

```bash
cd ~/ml-fastvlm &&
git switch main &&
git pull --ff-only origin main
```

### 6B · CPU 分析

```bash
set -o pipefail
D5=$(cat /tmp/ablation/resolution5.last) &&
python scripts/ablation/check_resolution6b.py "$D5" --expect full --brief |
  tee /tmp/ablation/resolution6b.txt
```

验收末行为 `PASS full: 6B` 开头。去掉 `--brief` 会显示各固定视图及各候选组相对 1280 单图的区间。

### 6A · 四卡运行和验收

```bash
unset RUN_ID
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=1 bash scripts/ablation/resolution6a.sh &&
CUDA_VISIBLE_DEVICES=0,1,2,3 EVAL_NPROC=4 SMOKE=0 bash scripts/ablation/resolution6a.sh &&
D6=$(cat /tmp/ablation/resolution6a.last) &&
python scripts/ablation/check_resolution6a.py "$D6" --expect full --brief
```

启动器在 smoke 和 full 结束时都自动验收，smoke 失败时不会开始 full。验收通过后分别更新 `resolution6a.smoke.last` 和 `resolution6a.last`。完整报告位于 `$D6/summary.txt`，日志在 `$D6/worker.log`。分配到六卡时，可将两处设备列表都改成 `0,1,2,3,4,5` 并设置 `EVAL_NPROC=6`。
