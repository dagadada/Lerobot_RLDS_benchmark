# LeRobot × RLDS Benchmark

本仓库用于对比 **LeRobot** 与 **RLDS (TFDS)** 两种数据后端在训练侧 *dataloader* 的端到端性能（吞吐 / 延迟 / p99 尾延迟），并提供一个最小公共对齐格式（canonical v1）用于公平对比。

## 报告

- 主要报告：[`LerobotAndRLDS.md`](./LerobotAndRLDS.md)
- 报告图片资产：[`docs/assets/`](./docs/assets/)

> 注：`exports/` 为本地生成的缓存、对齐数据、benchmark 结果与打包产物，**默认不进版本控制**（体积较大）。

## 代码入口

- `benchmark_dataload.py`：核心 benchmark（吞吐、p50/p90/p99、时间拆分等）
- `lerobotdataloader.py`：LeRobot 路径的数据加载与日志
- `Rldsdtaloader.py`：RLDS/TFDS 路径的数据加载与日志（文件名沿用现状）
- `aligned_export.py`：将不同后端对齐到 canonical v1，并导出到 `exports/aligned/`
- `plot_benchmarks.py`：从 `exports/benchmarks/` 汇总结果并生成图表
- `compare_rlds_lerobot_ep0_39.py`：episode 对齐/一致性相关的小脚本

## 环境与依赖

- 目前在本机探测到：**Python 3.12.7**

安装（不含 TF/RLDS）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

如果要跑 RLDS/TFDS 路径（需要 TensorFlow + TFDS）：

```bash
pip install -r requirements-rlds.txt
```

> TensorFlow 在不同平台/显卡/CPU 上依赖差异较大；如果你的环境需要 `tensorflow-cpu` 或特定版本，请按实际情况调整 `requirements-rlds.txt`。

## 运行示例（概览）

下面给一个“先跑 benchmark，再出图”的最小流程示意（具体参数以脚本 `--help` 为准）：

```bash
# 1) 跑 benchmark（会生成到 exports/benchmarks/ 与相关缓存目录）
python benchmark_dataload.py --help

# 2) 生成图表
python plot_benchmarks.py --help
```

## 仓库约定

- 大文件/数据/缓存统一放在 `exports/` 下生成，并通过 `.gitignore` 忽略。
- 报告需要展示的少量关键图表，复制到 `docs/assets/`，确保 GitHub 上可直接渲染。


