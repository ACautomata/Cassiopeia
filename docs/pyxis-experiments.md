# Pyxis 实验收口与 GitHub Release 打包

Pyxis 的实验日志、checkpoint、样本与报告一律不进入 git。`prepare`、`train`、
`evaluate`、`consistency`、`experiment` 和 `package` 都会拒绝写入未忽略的仓库路径；
大 checkpoint 与样本保存在持久挂载卷，仓库只保留代码与测试。

## 双模式实验

准备三份清单（真实数据或本地受控清单，许可与校验和记录在 manifest 中）：

- 配对训练/验证清单：`paired` 条目，train/val 划分；
- 无配对训练/验证清单：`unpaired` 条目（结构上无参考页字段），train/val 划分；
- 冻结配对测试清单：`paired` 条目，test 划分；`prepare` 会把它写入
  `frozen_test.json`，训练与阈值调参不得使用。

分别 `pyxis prepare` 后运行：

```bash
python -m pyxis experiment \
  --paired-manifest <data>/paired/manifest.json --paired-prepared <runs>/prepared/paired \
  --unpaired-manifest <data>/unpaired/manifest.json --unpaired-prepared <runs>/prepared/unpaired \
  --consistency-manifest <data>/frozen/manifest.json --consistency-prepared <runs>/prepared/frozen \
  --output <runs>/pyxis-smoke --seed 0 --iterations 1 --max-steps 5 \
  --preview-size 64 --hidden-dim 64 --smoke
```

输出目录包含：

- `paired/train/` 与 `unpaired/train/`：`config.json`、`metrics.jsonl`、
  `trajectories.jsonl`、`checkpoint_latest.pt`、`checkpoint_best.pt`、`report.json`；
- `paired/evaluate/` 与 `unpaired/evaluate/`：推理 `nop` 终止语义下的评测报告；
- `consistency/`：在冻结配对页上比较无配对代理指标与配对真值指标的排序一致性，
  含分组样本数、Spearman/Kendall 相关性、方向不一致与 top-1 不一致等失败案例；
- `experiment.json` / `experiment.md`：汇总两种模式的配置、指标、评测报告与
  checkpoint 引用（路径、格式、sha256）。

无配对奖励与无配对质量收益是代理指标，不是真实修复质量。当一致性报告判定
`inconsistent` 时，报告会显式警告不得把无配对指标解释为真实修复质量。

## 打包为 GitHub Release 资产

`pyxis package` 把实验记录（配置、指标、轨迹日志、报告）打包为 `.tar.gz`，
默认排除 checkpoint 与图片/PDF 样本，并在归档内 `manifest.json` 记录被排除大文件的
路径、大小与 sha256 作为引用：

```bash
python -m pyxis package \
  --runs <runs>/pyxis-smoke \
  --output <runs>/releases/pyxis-smoke-<commit>.tar.gz
```

发布时使用 GitHub Release 上传该归档（不提交到仓库）：

```bash
gh release create pyxis-smoke-<commit> <runs>/releases/pyxis-smoke-<commit>.tar.gz \
  --title "Pyxis smoke run <commit>" \
  --notes "Paired/unpaired smoke run records; checkpoints and samples remain on persistent storage."
```

`smoke` 运行只验证接口与训练闭环可运行，不承诺收敛或优于基线/现有 Cassiopeia pipeline。

## 验证集选择、研究评估与统计口径

`train` 默认每个 iteration 通过推理评测报告选择 `checkpoint_best.pt`；有 val 划分时
记录 `validation_reward`，没有 val 时明确报告 `train_batch_no_val_split` 回退。续训会
截断 checkpoint iteration 之后的 JSONL 记录，避免日志包含已回滚的迭代。

`evaluate` 与 `consistency` 仅在显式传入 `--allow-research-eval` 时加载本地研究评估
条目；训练仍只允许 train usage。一致性统计不将最终页与原页完全相同的候选计入秩相关，
同时报告总体及 mean per-page Spearman，二者都必须达到判定阈值。

固定训练长度下，每步固定步骤成本之和对所有等长轨迹都是同一常数偏移，因此训练本身
不会仅靠它形成短序列偏好；推理时的 `nop` 终止让序列长度在最终回报中实际变化。
