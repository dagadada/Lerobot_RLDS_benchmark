#!/usr/bin/env python3
"""
把 exports/benchmarks/* 下的 run 结果（result.json / by_workers.csv）汇总并画图。

默认会使用 2026-02-24 这批 run（用户在对话中给出的目录列表），并把图输出到：
  exports/benchmarks/_plots/20260224_runset/

用法：
  python3 plot_benchmarks.py
  python3 plot_benchmarks.py --out-dir /abs/path/to/out
  python3 plot_benchmarks.py --run-dirs /abs/run1 /abs/run2 ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

# Headless 环境（服务器/容器）下强制使用离屏后端，避免 Qt/xcb 依赖问题
matplotlib.use("Agg")

# 字体：在部分无 fontconfig 的环境里，中文会触发大量 glyph / findfont warning。
# 为了保证脚本在任何环境都“安静稳定”，默认使用 DejaVu Sans，并避免在图里使用中文标题。
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

import matplotlib.pyplot as plt
import pandas as pd


RUN_DIR_RE = re.compile(
    r"(?P<ts>\d{8}_\d{6})_"
    r"(?P<bench>m\d)_"
    r"(?P<backend>lerobot|rlds)_"
    r"ep(?P<ep>\d{4})_"
    r"n(?P<n>\d+)_"
    r"ms(?P<ms>\d+)"
    r"(?P<suffix>.*)$"
)


DEFAULT_RUN_DIRS = [
    # M1
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m1/lerobot/20260224_012011_m1_lerobot_ep0000_n50_ms5000/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m1/lerobot/20260224_012103_m1_lerobot_ep0400_n50_ms5000/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m1/rlds/20260224_013107_m1_rlds_ep0000_n50_ms5000/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m1/rlds/20260224_013156_m1_rlds_ep0400_n50_ms5000/",
    # M2 (lerobot 请用修复后的 v2)
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m2/lerobot/20260224_012224_m2_lerobot_ep0000_n50_ms5000_v2/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m2/lerobot/20260224_012234_m2_lerobot_ep0400_n50_ms5000_v2/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m2/rlds/20260224_013210_m2_rlds_ep0000_n50_ms5000/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m2/rlds/20260224_013222_m2_rlds_ep0400_n50_ms5000/",
    # M3 (noWork)
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m3/lerobot/20260224_012329_m3_lerobot_ep0000_n50_ms5000_noWork/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m3/lerobot/20260224_012432_m3_lerobot_ep0400_n50_ms5000_noWork/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m3/rlds/20260224_013256_m3_rlds_ep0000_n50_ms5000_noWork/",
    "/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/m3/rlds/20260224_013344_m3_rlds_ep0400_n50_ms5000_noWork/",
]


@dataclass(frozen=True)
class RunId:
    run_dir: str
    ts: str
    bench: str
    backend: str
    ep: int
    n: int
    max_steps: int
    suffix: str

    @property
    def tag(self) -> str:
        sfx = self.suffix.strip("_")
        sfx_part = f"_{sfx}" if sfx else ""
        return f"{self.ts}_{self.bench}_{self.backend}_ep{self.ep:04d}_n{self.n}_ms{self.max_steps}{sfx_part}"


def _parse_run_dir_name(run_dir: Path) -> Optional[RunId]:
    """
    优先用严格的目录名正则解析（旧版行为），解析失败则返回 None。
    注意：像 `20260224_015512_probe_m3_rlds_images` 这种命名不匹配本正则。
    """
    m = RUN_DIR_RE.match(run_dir.name)
    if not m:
        return None
    return RunId(
        run_dir=str(run_dir),
        ts=m.group("ts"),
        bench=m.group("bench"),
        backend=m.group("backend"),
        ep=int(m.group("ep")),
        n=int(m.group("n")),
        max_steps=int(m.group("ms")),
        suffix=m.group("suffix") or "",
    )


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_get(d: Dict[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _flatten_m1(run: RunId, result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    by_workers = _safe_get(result, "results.by_workers", []) or []
    cfg = result.get("config", {})
    for w in by_workers:
        best = w.get("best", {}) or {}
        it = best.get("iter_time_s", {}) or {}
        thr = (w.get("throughput", {}) or {}).copy()
        rows.append(
            {
                "run_dir": run.run_dir,
                "ts": run.ts,
                "bench": run.bench,
                "backend": run.backend,
                "ep": run.ep,
                "suffix": run.suffix,
                "workers": w.get("workers"),
                "ok": w.get("ok", False),
                "mode": _safe_get(result, "results.mode"),
                "batch_size": cfg.get("batch_size"),
                "iters": cfg.get("iters"),
                # throughput
                "throughput_batches_per_s": thr.get("batches_per_s"),
                "throughput_steps_per_s": thr.get("steps_per_s"),
                # latency (iter)
                "iter_mean_s": it.get("mean_s"),
                "iter_p50_s": it.get("p50_s"),
                "iter_p90_s": it.get("p90_s"),
                "iter_p99_s": it.get("p99_s"),
                "first_batch_s": best.get("first_batch_s"),
                # resources
                "maxrss_mb": _safe_get(best, "run_resources.maxrss_mb"),
                "cpu_pct_allcores_avg": _safe_get(best, "run_resources.cpu_pct_allcores_avg"),
                "disk_read_mb_s": _safe_get(best, "run_resources.disk.read_mb_s"),
            }
        )
    return rows


def _flatten_m2(run: RunId, result: Dict[str, Any]) -> List[Dict[str, Any]]:
    # 只画 align 部分（dump 只是准备阶段）
    rows: List[Dict[str, Any]] = []
    align = _safe_get(result, "results.align", {}) or {}
    cfg = result.get("config", {})
    by_workers = align.get("by_workers", []) or []
    for w in by_workers:
        thr = (w.get("throughput", {}) or {}).copy()
        et = (w.get("episode_time_s", {}) or {}).copy()
        rows.append(
            {
                "run_dir": run.run_dir,
                "ts": run.ts,
                "bench": run.bench,
                "backend": run.backend,
                "ep": run.ep,
                "suffix": run.suffix,
                "workers": w.get("workers"),
                "ok": w.get("ok", False),
                "mode": align.get("mode"),
                "batch_size": cfg.get("batch_size"),
                "iters": cfg.get("iters"),
                "episodes": w.get("episodes"),
                "steps": w.get("steps"),
                # throughput (align)
                "throughput_episodes_per_s": thr.get("episodes_per_s"),
                "throughput_steps_per_s": thr.get("steps_per_s"),
                # latency (episode align time)
                "align_ep_mean_s": et.get("mean_s"),
                "align_ep_p50_s": et.get("p50_s"),
                "align_ep_p90_s": et.get("p90_s"),
                "align_ep_p99_s": et.get("p99_s"),
                # resources
                "maxrss_mb": _safe_get(w, "resources.maxrss_mb"),
                "cpu_pct_allcores_avg": _safe_get(w, "resources.cpu_pct_allcores_avg"),
                "disk_write_mb_s": _safe_get(w, "resources.disk.write_mb_s"),
            }
        )
    return rows


def _flatten_m3(run: RunId, result: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    by_workers = _safe_get(result, "results.by_workers", []) or []
    cfg = result.get("config", {})
    for w in by_workers:
        best = w.get("best", {}) or {}
        total = best.get("total_time_s", {}) or {}
        data_t = best.get("data_time_s", {}) or {}
        align_t = best.get("align_time_s", {}) or {}
        work_t = best.get("work_time_s", {}) or {}
        thr = (w.get("throughput", {}) or {}).copy()
        rows.append(
            {
                "run_dir": run.run_dir,
                "ts": run.ts,
                "bench": run.bench,
                "backend": run.backend,
                "ep": run.ep,
                "suffix": run.suffix,
                "workers": w.get("workers"),
                "ok": w.get("ok", False),
                "mode": _safe_get(result, "results.mode"),
                "device": _safe_get(result, "results.device"),
                "batch_size": cfg.get("batch_size"),
                "iters": cfg.get("iters"),
                # throughput (loop)
                "throughput_iters_per_s": thr.get("iters_per_s"),
                # latency (total)
                "total_mean_s": total.get("mean_s"),
                "total_p50_s": total.get("p50_s"),
                "total_p90_s": total.get("p90_s"),
                "total_p99_s": total.get("p99_s"),
                "first_batch_s": best.get("first_batch_s"),
                # breakdown means
                "data_mean_s": data_t.get("mean_s"),
                "align_mean_s": align_t.get("mean_s"),
                "work_mean_s": work_t.get("mean_s"),
                # resources
                "maxrss_mb": _safe_get(best, "run_resources.maxrss_mb"),
                "cpu_pct_allcores_avg": _safe_get(best, "run_resources.cpu_pct_allcores_avg"),
                "disk_read_mb_s": _safe_get(best, "run_resources.disk.read_mb_s"),
            }
        )
    return rows


def load_and_flatten(run_dir: Path) -> Tuple[RunId, List[Dict[str, Any]]]:
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"缺少 result.json: {result_path}")
    result = _read_json(result_path)

    # 解析 run 元信息：
    # - 先尝试严格目录名（兼容老版本）
    # - 再 fallback：从 result.json 推断 bench/backend，并从 config 推断 ep/n/max_steps
    run = _parse_run_dir_name(run_dir)
    if run is None:
        name = run_dir.name
        ts = name[:15] if re.match(r"^\d{8}_\d{6}", name[:15]) else "unknown_ts"
        bench = str(result.get("bench") or _safe_get(result, "config.bench") or "unknown_bench")
        backend = str(result.get("backend") or _safe_get(result, "config.backend") or "unknown_backend")
        cfg = result.get("config", {}) or {}
        ep = 0
        m_ep = re.search(r"ep(\d{4})", name)
        if m_ep:
            ep = int(m_ep.group(1))
        else:
            # probe 类目录通常不带 ep，退化为 start_episode
            ep = int(cfg.get("start_episode", 0) or 0)
        n = int(cfg.get("num_episodes", 0) or 0)
        max_steps = int(cfg.get("max_steps", 0) or 0)
        suffix = ""
        if ts != "unknown_ts" and len(name) > 16:
            suffix = name[16:]
        run = RunId(
            run_dir=str(run_dir),
            ts=ts,
            bench=bench,
            backend=backend,
            ep=ep,
            n=n,
            max_steps=max_steps,
            suffix=suffix,
        )

    bench = run.bench
    if bench == "m1":
        rows = _flatten_m1(run, result)
    elif bench == "m2":
        rows = _flatten_m2(run, result)
    elif bench == "m3":
        rows = _flatten_m3(run, result)
    else:
        raise ValueError(f"未知 bench: {bench} ({run_dir})")
    return run, rows


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _savefig(path: Path) -> None:
    _ensure_dir(path.parent)
    plt.savefig(path, dpi=180, bbox_inches="tight")


def _plot_workers_vs(
    df: pd.DataFrame,
    bench: str,
    ep: int,
    y_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
    *,
    y_scale: str = "linear",
) -> None:
    sub = df[(df["bench"] == bench) & (df["ep"] == ep)].copy()
    sub = sub[sub["ok"] == True]  # noqa: E712
    if sub.empty or y_col not in sub.columns:
        return

    sub = sub.dropna(subset=["workers", y_col])
    if sub.empty:
        return

    # 保证 workers 排序
    sub["workers"] = sub["workers"].astype(int)
    sub = sub.sort_values(["backend", "workers"])

    plt.figure(figsize=(8.5, 4.8))
    for backend, g in sub.groupby("backend", sort=True):
        plt.plot(g["workers"], g[y_col], marker="o", linewidth=2, label=str(backend))

    plt.grid(True, alpha=0.25)
    plt.yscale(y_scale)
    plt.xlabel("workers")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    _savefig(out_path)
    plt.close()


def _sec_to_ms(x: pd.Series) -> pd.Series:
    return x.astype(float) * 1000.0


def _ax_plot_workers_vs(
    ax: Any,
    df: pd.DataFrame,
    *,
    bench: str,
    ep: int,
    y_col: str,
    ylabel: str,
    title: str,
    y_scale: str = "linear",
) -> None:
    sub = df[(df["bench"] == bench) & (df["ep"] == ep)].copy()
    sub = sub[sub["ok"] == True]  # noqa: E712
    if sub.empty or y_col not in sub.columns:
        ax.axis("off")
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        return

    sub = sub.dropna(subset=["workers", y_col])
    if sub.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "no data", ha="center", va="center")
        return

    sub["workers"] = sub["workers"].astype(int)
    sub = sub.sort_values(["backend", "workers"])

    for backend, g in sub.groupby("backend", sort=True):
        ax.plot(g["workers"], g[y_col], marker="o", linewidth=2, label=str(backend))

    ax.grid(True, alpha=0.25)
    ax.set_yscale(y_scale)
    ax.set_xlabel("workers")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)


def plot_four_up(df: pd.DataFrame, *, bench: str, out_path: Path, suptitle: str) -> None:
    """
    四宫格(2x2)：
      (0,0) ep0000 throughput
      (0,1) ep0000 latency p99
      (1,0) ep0400 throughput
      (1,1) ep0400 latency p99
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    if bench == "m1":
        thr_col = "throughput_steps_per_s"
        thr_ylabel = "steps/s"
        lat_src = "iter_p99_s"
        lat_ylabel = "ms"
        lat_title = "iter latency p99"
    elif bench == "m2":
        thr_col = "throughput_steps_per_s"
        thr_ylabel = "steps/s"
        lat_src = "align_ep_p99_s"
        lat_ylabel = "ms/episode"
        lat_title = "align ep latency p99"
    else:  # m3
        thr_col = "throughput_iters_per_s"
        thr_ylabel = "iters/s"
        lat_src = "total_p99_s"
        lat_ylabel = "ms/iter"
        lat_title = "total latency p99"

    sub = df[df["bench"] == bench].copy()
    if lat_src in sub.columns:
        sub[f"{lat_src}_ms"] = _sec_to_ms(sub[lat_src])

    # ep0000
    _ax_plot_workers_vs(
        axes[0, 0],
        sub,
        bench=bench,
        ep=0,
        y_col=thr_col,
        ylabel=thr_ylabel,
        title="ep0000 throughput",
        y_scale="linear",
    )
    _ax_plot_workers_vs(
        axes[0, 1],
        sub,
        bench=bench,
        ep=0,
        y_col=f"{lat_src}_ms",
        ylabel=lat_ylabel,
        title=f"ep0000 {lat_title}",
        y_scale="log",
    )

    # ep0400
    _ax_plot_workers_vs(
        axes[1, 0],
        sub,
        bench=bench,
        ep=400,
        y_col=thr_col,
        ylabel=thr_ylabel,
        title="ep0400 throughput",
        y_scale="linear",
    )
    _ax_plot_workers_vs(
        axes[1, 1],
        sub,
        bench=bench,
        ep=400,
        y_col=f"{lat_src}_ms",
        ylabel=lat_ylabel,
        title=f"ep0400 {lat_title}",
        y_scale="log",
    )

    # legend：如果有任何一个子图画了线，取第一个 axes 的 handles/labels
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)

def _load_core_points_if_any(run_dir: Path) -> Optional[pd.DataFrame]:
    p = run_dir / "core_metrics.json"
    if not p.exists():
        return None
    raw = _read_json(p)
    pts = raw.get("points", []) or []
    if not pts:
        return None
    df = pd.DataFrame(pts)
    if df.empty:
        return None
    df["run_dir"] = str(run_dir)
    df["backend"] = raw.get("backend")
    return df


def plot_time_breakdown_pies(
    run_dirs: List[Path],
    *,
    out_path: Path,
    suptitle: str,
    show_pct: bool = False,
    include_first_batch_slice: bool = False,
    exclude_workers: Optional[set[int]] = None,
    only_workers: Optional[set[int]] = None,
    workers_per_row: Optional[int] = None,
) -> None:
    """
    画“时间占比”饼图（按 workers 分列）：
      - 总时间近似为：first_batch_s + iter_mean_s * iter_count
      - RLDS 若有 profile：iter 时间进一步拆成 getnext / to_numpy / other

    注意：decoded_image_mb_s / steps_per_cpu_core / maxrss_mb 等不是时间，不纳入饼图比例，
    仅作为注释信息展示。
    """
    runs: List[Tuple[str, Path, Dict[str, Any]]] = []
    for rd in run_dirs:
        r = _read_json(rd / "result.json")
        backend = str(r.get("backend") or _safe_get(r, "config.backend") or "unknown")
        runs.append((backend, rd, r))

    # 尝试加载 core_metrics points，用于注释 decoded_image_mb_s/steps_per_cpu_core
    core_pts = []
    for _, rd, _ in runs:
        dfc = _load_core_points_if_any(rd)
        if dfc is not None:
            core_pts.append(dfc)
    core_df = pd.concat(core_pts, ignore_index=True) if core_pts else None

    # 收集 workers 列表（取并集并排序）
    workers_all: List[int] = []
    for _, _, r in runs:
        for w in (_safe_get(r, "results.by_workers", []) or []):
            if "workers" in w:
                workers_all.append(int(w["workers"]))
    workers = sorted(set(workers_all))
    if exclude_workers:
        workers = [w for w in workers if int(w) not in exclude_workers]
    if only_workers is not None:
        workers = [w for w in workers if int(w) in only_workers]
    if not workers:
        raise RuntimeError("no workers found in results.by_workers")

    backends = [b for b, _, _ in runs]

    wpr = int(workers_per_row) if workers_per_row else int(len(workers))
    wpr = max(1, min(wpr, len(workers)))
    w_rows = int((len(workers) + wpr - 1) // wpr)
    nrows = int(len(runs) * w_rows)
    ncols = int(wpr)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * len(runs) * w_rows), constrained_layout=True)
    if nrows == 1:
        axes = [axes]  # type: ignore[assignment]

    def _find_core_point(backend: str, run_dir: Path, wk: int) -> Dict[str, Any]:
        if core_df is None:
            return {}
        sub = core_df[(core_df.get("run_dir") == str(run_dir)) & (core_df.get("workers") == wk)]
        if sub.empty:
            return {}
        row = sub.iloc[0].to_dict()
        # backend 校验：不严格
        _ = backend
        return row

    for r_i, (backend, rd, r) in enumerate(runs):
        by_workers = _safe_get(r, "results.by_workers", []) or []
        # 映射 workers -> entry
        w_map = {int(x.get("workers")): x for x in by_workers if x.get("workers") is not None}

        for idx, wk in enumerate(workers):
            rr = int(idx // wpr)
            cc = int(idx % wpr)
            ax = axes[int(r_i * w_rows + rr)][cc]  # type: ignore[index]
            entry = w_map.get(wk)
            if not entry:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{backend} w={wk}\nno data", ha="center", va="center")
                continue

            best = entry.get("best", {}) or {}
            first_batch_s = float(best.get("first_batch_s") or 0.0)
            # 两类计时：
            # - m1: iter_time_s
            # - m3: total_time_s + data/align/work_time_s
            it = best.get("iter_time_s", {}) or {}
            tt = best.get("total_time_s", {}) or {}

            iter_mean_s = float(it.get("mean_s") or 0.0)
            iter_count = int(it.get("count") or 0)
            iter_total_s = max(iter_mean_s * iter_count, 0.0)

            total_mean_s = float(tt.get("mean_s") or 0.0)
            total_count = int(tt.get("count") or 0)
            total_total_s = max(total_mean_s * total_count, 0.0)

            # m3 breakdown
            dt = best.get("data_time_s", {}) or {}
            at = best.get("align_time_s", {}) or {}
            wt = best.get("work_time_s", {}) or {}
            data_total_s = max(float(dt.get("mean_s") or 0.0) * total_count, 0.0)
            align_total_s = max(float(at.get("mean_s") or 0.0) * total_count, 0.0)
            work_total_s = max(float(wt.get("mean_s") or 0.0) * total_count, 0.0)

            # resources
            maxrss_mb = _safe_get(best, "run_resources.maxrss_mb")

            # RLDS profile breakdown (per iter)
            prof = best.get("profile", {}) or {}
            getnext_mean = _safe_get(prof, "getnext_s.mean_s", 0.0) or 0.0
            tonp_mean = _safe_get(prof, "to_numpy_s.mean_s", 0.0) or 0.0
            getnext_total = max(float(getnext_mean) * iter_count, 0.0)
            tonp_total = max(float(tonp_mean) * iter_count, 0.0)
            other_total = max(iter_total_s - getnext_total - tonp_total, 0.0)

            labels: List[str] = []
            sizes: List[float] = []

            # 用户偏好：不单独区分 first_batch vs iter_loop / total；
            # 因此默认把 first_batch 时间并入 other（或并入总量）。
            #
            # m3: 优先画 data/align/work/other（更直观，也适用于 lerobot/rlds）
            if total_count > 0 and total_total_s > 0 and ("data_time_s" in best):
                other_m3 = max(total_total_s - data_total_s - align_total_s - work_total_s, 0.0)
                labels = ["data", "align", "work", "other"]
                sizes = [
                    data_total_s,
                    align_total_s,
                    work_total_s,
                    other_m3 + (first_batch_s if not include_first_batch_slice else 0.0),
                ]
                if include_first_batch_slice:
                    labels = ["first_batch", *labels]
                    sizes = [first_batch_s, *sizes]
            else:
                # m1: 如果是 RLDS 且有 profile，则按 getnext/to_numpy/other 拆分；
                # 否则退化为 iter_total 单块。
                if backend == "rlds" and prof and iter_count > 0 and iter_total_s > 0:
                    labels = ["getnext", "to_numpy", "other"]
                    sizes = [
                        getnext_total,
                        tonp_total,
                        other_total + (first_batch_s if not include_first_batch_slice else 0.0),
                    ]
                    if include_first_batch_slice:
                        labels = ["first_batch", *labels]
                        sizes = [first_batch_s, *sizes]
                else:
                    labels = ["iter_total"]
                    sizes = [iter_total_s + (first_batch_s if not include_first_batch_slice else 0.0)]
                    if include_first_batch_slice:
                        labels = ["first_batch", "iter_total"]
                        sizes = [first_batch_s, iter_total_s]

            # 处理全 0 的极端情况
            if sum(sizes) <= 0:
                ax.axis("off")
                ax.text(0.5, 0.5, f"{backend} w={wk}\nzero total", ha="center", va="center")
                continue

            ax.pie(
                sizes,
                labels=None,
                autopct=("%1.1f%%" if show_pct else None),
                startangle=90,
                counterclock=False,
            )
            ax.set_title(f"{backend} | workers={wk}", fontsize=10)

            # 注释额外指标（非时间）
            core_point = _find_core_point(backend, rd, wk)
            decoded_mb_s = core_point.get("decoded_image_mb_s")
            steps_per_cpu_core = core_point.get("steps_per_cpu_core")
            note_lines = []
            if decoded_mb_s is not None:
                note_lines.append(f"decoded_image_mb_s={decoded_mb_s:.1f}")
            if steps_per_cpu_core is not None:
                note_lines.append(f"steps_per_cpu_core={steps_per_cpu_core:.1f}")
            if maxrss_mb is not None:
                try:
                    note_lines.append(f"maxrss_mb={float(maxrss_mb):.0f}")
                except Exception:
                    note_lines.append(f"maxrss_mb={maxrss_mb}")
            note_lines.append(f"first_batch_s={first_batch_s:.3f}")
            if total_count > 0 and total_total_s > 0 and ("data_time_s" in best):
                note_lines.append(f"total_mean_s={total_mean_s:.4f} (n={total_count})")
                note_lines.append(f"data/align/work mean_s={float(dt.get('mean_s') or 0.0):.4f}/{float(at.get('mean_s') or 0.0):.5f}/{float(wt.get('mean_s') or 0.0):.4f}")
                # RLDS 额外注释 profile
                if backend == "rlds" and prof and iter_count > 0:
                    note_lines.append(f"getnext_mean_s={float(getnext_mean):.4f}, to_numpy_mean_s={float(tonp_mean):.4f}")
            else:
                note_lines.append(f"iter_mean_s={iter_mean_s:.4f} (n={iter_count})")
            ax.text(0.02, 0.02, "\n".join(note_lines), transform=ax.transAxes, fontsize=8, va="bottom")

            # legend 放第一个子图的旁边更清晰：这里只在左上角子图放一次
            if r_i == 0 and idx == 0:
                ax.legend(labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)

    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)

def plot_lerobot_profile_pies(
    run_dir: Path,
    *,
    out_path: Path,
    suptitle: str,
    show_pct: bool = False,
    exclude_workers: Optional[set[int]] = None,
    only_workers: Optional[set[int]] = None,
    workers_per_row: Optional[int] = None,
) -> None:
    """
    基于 LeRobot 的 best.profile（在 result.json 中）画“占比饼图”（按 workers 分列）。

    关键说明（对应 benchmark_dataload.py 的注释口径）：
      - sample_fetch_s_sum ≈ Sample + Read + (video open/seek/decode 的主要部分, images=True 时)
      - sample_extract_s_sum ≈ 数值字段 transform/cast/split
      - sample_image_convert_s_sum ≈ 图像格式转换（CHW float01 -> uint8 HWC）
      - collate_s ≈ 组 batch（np.stack 等）
    """
    r = _read_json(run_dir / "result.json")
    by_workers = _safe_get(r, "results.by_workers", []) or []
    if not by_workers:
        raise RuntimeError(f"no results.by_workers in {run_dir}")

    # 仅保留 ok 且存在 profile 的 workers
    rows = []
    for w in by_workers:
        if not w.get("ok", False):
            continue
        if exclude_workers and (w.get("workers") is not None) and int(w.get("workers")) in exclude_workers:
            continue
        if only_workers is not None and (w.get("workers") is not None) and int(w.get("workers")) not in only_workers:
            continue
        best = (w.get("best", {}) or {})
        prof = (best.get("profile", {}) or {})
        if not isinstance(prof, dict) or prof.get("backend") != "lerobot":
            continue
        rows.append((int(w.get("workers")), best, prof))
    if not rows:
        raise RuntimeError(f"no lerobot best.profile found in {run_dir}")

    rows.sort(key=lambda x: x[0])
    workers = [wk for wk, _, _ in rows]
    wpr = int(workers_per_row) if workers_per_row else int(len(workers))
    wpr = max(1, min(wpr, len(workers)))
    w_rows = int((len(workers) + wpr - 1) // wpr)
    nrows = int(w_rows)
    ncols = int(wpr)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows), constrained_layout=True)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]  # type: ignore[attr-defined]

    legend_labels = [
        "fetch (read+decode approx)",
        "extract",
        "img_convert",
        "collate",
        "other",
    ]

    for i, (wk, best, prof) in enumerate(rows):
        ax = axes_flat[i]
        def _tot(name: str) -> float:
            d = prof.get(name, {}) or {}
            try:
                return float(d.get("mean_s") or 0.0) * float(d.get("count") or 0.0)
            except Exception:
                return 0.0

        fetch = _tot("sample_fetch_s_sum")
        extract = _tot("sample_extract_s_sum")
        imgc = _tot("sample_image_convert_s_sum")
        coll = _tot("collate_s")
        sample_total = _tot("sample_total_s_sum")
        other = max(sample_total - fetch - extract - imgc, 0.0)

        sizes = [fetch, extract, imgc, coll, other]
        if sum(sizes) <= 0:
            ax.axis("off")
            ax.text(0.5, 0.5, f"workers={wk}\nzero total", ha="center", va="center")
            continue

        ax.pie(
            sizes,
            labels=None,
            autopct=("%1.1f%%" if show_pct else None),
            startangle=90,
            counterclock=False,
        )
        ax.set_title(f"workers={wk}", fontsize=11)

        # 注释：对齐总循环时间（如果存在）
        tt = best.get("total_time_s", {}) or {}
        note = []
        try:
            note.append(f"total_mean_s={float(tt.get('mean_s') or 0.0):.4f} (n={int(tt.get('count') or 0)})")
        except Exception:
            pass
        # 也给出 data_time_s 作为参考
        dt = best.get("data_time_s", {}) or {}
        try:
            note.append(f"data_mean_s={float(dt.get('mean_s') or 0.0):.4f}")
        except Exception:
            pass
        ax.text(0.02, 0.02, "\n".join(note), transform=ax.transAxes, fontsize=8, va="bottom")

    # 多出来的子图关掉
    for j in range(len(rows), len(axes_flat)):
        axes_flat[j].axis("off")

    # legend 放整张图外侧
    fig.legend(legend_labels, loc="center right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)

def plot_lerobot_profile_bars_compare(
    run_dirs: List[Path],
    *,
    out_path: Path,
    suptitle: str,
    exclude_workers: Optional[set[int]] = None,
    only_workers: Optional[set[int]] = None,
) -> None:
    """
    两个 LeRobot run 的 profile 分段柱状图对比：
      - 每个 workers 一个子图
      - x 轴：fetch / extract / img_convert / collate / other
      - 每项两根柱：runA vs runB
    """
    if len(run_dirs) != 2:
        raise RuntimeError("plot_lerobot_profile_bars_compare 需要 2 个 run_dirs")

    runs = []
    for rd in run_dirs:
        r = _read_json(rd / "result.json")
        runs.append((rd, r))

    def _rows_for_run(rd: Path, r: Dict[str, Any]) -> Dict[int, Dict[str, float]]:
        by_workers = _safe_get(r, "results.by_workers", []) or []
        out: Dict[int, Dict[str, float]] = {}
        for w in by_workers:
            if not w.get("ok", False):
                continue
            wk = int(w.get("workers"))
            if exclude_workers and wk in exclude_workers:
                continue
            best = (w.get("best", {}) or {})
            prof = (best.get("profile", {}) or {})
            if not isinstance(prof, dict) or prof.get("backend") != "lerobot":
                continue

            def _mean(name: str) -> float:
                d = prof.get(name, {}) or {}
                try:
                    return float(d.get("mean_s") or 0.0)
                except Exception:
                    return 0.0

            fetch = _mean("sample_fetch_s_sum")
            extract = _mean("sample_extract_s_sum")
            imgc = _mean("sample_image_convert_s_sum")
            coll = _mean("collate_s")
            sample_total = _mean("sample_total_s_sum")
            other = max(sample_total - fetch - extract - imgc, 0.0)
            out[wk] = {
                "fetch": fetch,
                "extract": extract,
                "img_convert": imgc,
                "collate": coll,
                "other": other,
            }
        return out

    a_dir, a_r = runs[0]
    b_dir, b_r = runs[1]
    a = _rows_for_run(a_dir, a_r)
    b = _rows_for_run(b_dir, b_r)

    workers = sorted(set(a.keys()) & set(b.keys()))
    if only_workers is not None:
        workers = [w for w in workers if int(w) in only_workers]
    if not workers:
        raise RuntimeError("两个 run 没有共同 workers（或都被 exclude 掉了）")

    labels = ["fetch", "extract", "img_convert", "collate", "other"]
    x = list(range(len(labels)))
    width = 0.38

    # 1 行 N 列子图
    ncols = len(workers)
    fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.2), constrained_layout=True)
    if ncols == 1:
        axes = [axes]  # type: ignore[assignment]

    # 图例标签：用短名，避免目录名太长影响可读性
    a_name = _pretty_label_for_run(a_dir, "lerobot")
    b_name = _pretty_label_for_run(b_dir, "lerobot")

    for ax, wk in zip(axes, workers):
        a_vals = [float(a[wk].get(k, 0.0)) * 1000.0 for k in labels]  # ms
        b_vals = [float(b[wk].get(k, 0.0)) * 1000.0 for k in labels]  # ms
        ax.bar([i - width / 2 for i in x], a_vals, width=width, label=a_name)
        ax.bar([i + width / 2 for i in x], b_vals, width=width, label=b_name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("ms per batch")
        ax.set_title(f"workers={wk}", fontsize=11)
        ax.grid(True, axis="y", alpha=0.25)

    # 统一 legend
    handles, leg_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, leg_labels, loc="upper right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)

def plot_rlds_profile_pies(
    run_dir: Path,
    *,
    out_path: Path,
    suptitle: str,
    show_pct: bool = False,
    exclude_workers: Optional[set[int]] = None,
    only_workers: Optional[set[int]] = None,
    workers_per_row: Optional[int] = None,
) -> None:
    """
    基于 RLDS 的 best.profile（result.json 中）画“占比饼图”（按 workers 分列）。

    注意：getnext_s 包含 flatten/parsing + Sample+Read + Decode + tf.data 内部 batch/prefetch，
    to_numpy_s 是 Tensor -> numpy + Python 组装开销。
    """
    r = _read_json(run_dir / "result.json")
    by_workers = _safe_get(r, "results.by_workers", []) or []
    if not by_workers:
        raise RuntimeError(f"no results.by_workers in {run_dir}")

    rows = []
    for w in by_workers:
        if not w.get("ok", False):
            continue
        if exclude_workers and (w.get("workers") is not None) and int(w.get("workers")) in exclude_workers:
            continue
        if only_workers is not None and (w.get("workers") is not None) and int(w.get("workers")) not in only_workers:
            continue
        best = (w.get("best", {}) or {})
        prof = (best.get("profile", {}) or {})
        if not isinstance(prof, dict) or prof.get("backend") != "rlds":
            continue
        rows.append((int(w.get("workers")), best, prof))
    if not rows:
        raise RuntimeError(f"no rlds best.profile found in {run_dir}")

    rows.sort(key=lambda x: x[0])
    workers = [wk for wk, _, _ in rows]
    wpr = int(workers_per_row) if workers_per_row else int(len(workers))
    wpr = max(1, min(wpr, len(workers)))
    w_rows = int((len(workers) + wpr - 1) // wpr)
    nrows = int(w_rows)
    ncols = int(wpr)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows), constrained_layout=True)
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]  # type: ignore[attr-defined]

    legend_labels = ["getnext (read+decode+tf.data)", "to_numpy", "other"]

    for i, (wk, best, prof) in enumerate(rows):
        ax = axes_flat[i]
        def _tot(name: str) -> float:
            d = prof.get(name, {}) or {}
            try:
                return float(d.get("mean_s") or 0.0) * float(d.get("count") or 0.0)
            except Exception:
                return 0.0

        getnext = _tot("getnext_s")
        tonp = _tot("to_numpy_s")

        # 基准总量：优先用 m3 的 total_time_s，其次 m1 的 iter_time_s
        tt = best.get("total_time_s", {}) or {}
        it = best.get("iter_time_s", {}) or {}
        total = 0.0
        try:
            if tt.get("count"):
                total = float(tt.get("mean_s") or 0.0) * float(tt.get("count") or 0.0)
            elif it.get("count"):
                total = float(it.get("mean_s") or 0.0) * float(it.get("count") or 0.0)
        except Exception:
            total = 0.0

        other = max(total - getnext - tonp, 0.0) if total > 0 else 0.0
        sizes = [getnext, tonp, other]

        # fallback：如果 total 不可用，就只用 getnext+to_numpy 做归一化（other=0）
        if sum(sizes) <= 0:
            sizes = [getnext, tonp, 0.0]

        if sum(sizes) <= 0:
            ax.axis("off")
            ax.text(0.5, 0.5, f"workers={wk}\nzero total", ha="center", va="center")
            continue

        ax.pie(
            sizes,
            labels=None,
            autopct=("%1.1f%%" if show_pct else None),
            startangle=90,
            counterclock=False,
        )
        ax.set_title(f"workers={wk}", fontsize=11)

        note = []
        try:
            if tt.get("count"):
                note.append(f"total_mean_s={float(tt.get('mean_s') or 0.0):.4f} (n={int(tt.get('count') or 0)})")
        except Exception:
            pass
        ax.text(0.02, 0.02, "\n".join(note), transform=ax.transAxes, fontsize=8, va="bottom")

    # 多出来的子图关掉
    for j in range(len(rows), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.legend(legend_labels, loc="center right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)


def _scan_run_dirs(scan_root: Path) -> List[Path]:
    # 找到所有 result.json，再取其父目录作为 run_dir
    run_dirs = sorted({p.parent for p in scan_root.rglob("result.json")})
    return run_dirs


def _ts_time_hhmmss(ts: str) -> Optional[int]:
    # ts: YYYYMMDD_HHMMSS
    if not re.match(r"^\d{8}_\d{6}$", ts):
        return None
    return int(ts.split("_", 1)[1])


def _load_core_metrics(run_dir: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    读取 core_metrics.json，并返回：
      - raw dict
      - points dataframe（每行一个 workers）
    """
    p = run_dir / "core_metrics.json"
    if not p.exists():
        raise FileNotFoundError(f"缺少 core_metrics.json: {p}")
    raw = _read_json(p)
    points = raw.get("points", []) or []
    df = pd.DataFrame(points)
    if df.empty:
        raise RuntimeError(f"core_metrics.json points 为空: {p}")
    df["run_dir"] = str(run_dir)
    # backend/bench 可能在 raw 顶层
    df["backend"] = raw.get("backend", df.get("backend", None))
    df["bench"] = raw.get("bench", df.get("bench", None))
    return raw, df


def _parse_exclude_workers_arg(s: Optional[str]) -> set[int]:
    if not s:
        return set()
    out: set[int] = set()
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out


def _parse_only_workers_arg(s: Optional[str]) -> Optional[set[int]]:
    """
    返回 None 表示不限制；否则返回允许的 workers 集合。
    """
    if not s:
        return None
    out: set[int] = set()
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out if out else None


def _pretty_label_for_run(run_dir: Path, backend: str | None = None) -> str:
    """
    把冗长的 run 目录名映射成更短、更适合图例的标签。
    规则是 best-effort：优先识别常见关键字（framecache/cache/profile 等）。
    """
    name = run_dir.name
    b = (backend or "").strip().lower()
    if b == "rlds":
        return "RLDS"
    if b == "lerobot":
        # framecache
        if "framecacheRO" in name or "framecache_ro" in name.lower():
            return "LeRobot framecacheRO"
        if "framecacheW" in name or "framecache_w" in name.lower():
            return "LeRobot framecacheW"
        # cache variants
        if "CACHE_RO" in name:
            return "LeRobot cacheRO"
        if "CACHE_WRITE" in name:
            return "LeRobot cacheWRITE"
        return "LeRobot baseline"
    # unknown backend：尽量短一点
    return b if b else name


def _run_dir_ts_hhmmss(run_dir: Path) -> str:
    """
    从目录名前缀 YYYYMMDD_HHMMSS 提取 HHMMSS；失败返回空串。
    """
    m = re.match(r"^(?P<ts>\d{8}_(?P<hhmmss>\d{6}))", run_dir.name)
    if not m:
        return ""
    return str(m.group("hhmmss") or "")


def plot_core_metrics_4up(
    dfs: List[pd.DataFrame],
    *,
    out_path: Path,
    suptitle: str,
    label_by: str = "label",
) -> None:
    """
    用 core_metrics.json 画 2x2 四宫格（多条曲线对比）：
      - effective_steps_per_s vs workers
      - p50_batch_ms vs workers
      - p99_batch_ms vs workers
      - disk_read_mb_s vs workers
    """
    df = pd.concat(dfs, ignore_index=True)
    # 兼容老调用：如果没提供 label 列，就回退用 backend
    if "label" not in df.columns and "backend" in df.columns:
        df["label"] = df["backend"]
    df = df.dropna(subset=["workers"])
    df["workers"] = df["workers"].astype(int)
    df = df.sort_values([label_by, "workers"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    # disk 字段兼容：新口径优先 disk_read_effective_mb_s，其次 disk_read_mb_s
    disk_col = "disk_read_effective_mb_s" if "disk_read_effective_mb_s" in df.columns else "disk_read_mb_s"

    plots = [
        ("effective_steps_per_s", "steps/s", "Throughput (effective_steps_per_s)", "linear"),
        ("p50_batch_ms", "ms/batch", "Latency p50 (p50_batch_ms)", "log"),
        ("p99_batch_ms", "ms/batch", "Latency p99 (p99_batch_ms)", "log"),
        (disk_col, "MB/s", f"Disk read ({disk_col})", "linear"),
    ]

    for ax, (col, ylabel, title, yscale) in zip(axes.flatten(), plots):
        if col not in df.columns:
            ax.axis("off")
            ax.text(0.5, 0.5, f"missing: {col}", ha="center", va="center")
            continue
        sub = df.dropna(subset=[col])
        if sub.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, f"no data: {col}", ha="center", va="center")
            continue

        for label, g in sub.groupby(label_by, sort=True):
            ax.plot(g["workers"], g[col], marker="o", linewidth=2, label=str(label))

        ax.grid(True, alpha=0.25)
        ax.set_xlabel("workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_yscale(yscale)

    # 统一 legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)

def plot_core_metrics_6up(
    dfs: List[pd.DataFrame],
    *,
    out_path: Path,
    suptitle: str,
    label_by: str = "label",
) -> None:
    """
    2x3 六宫格（多条曲线对比），用于一次看更多指标：
      - effective_steps_per_s
      - p50_batch_ms
      - p99_batch_ms
      - disk_read_effective_mb_s (fallback disk_read_mb_s)
      - decoded_image_mb_s
      - steps_per_cpu_core
    """
    df = pd.concat(dfs, ignore_index=True)
    if "label" not in df.columns and "backend" in df.columns:
        df["label"] = df["backend"]
    df = df.dropna(subset=["workers"])
    df["workers"] = df["workers"].astype(int)
    df = df.sort_values([label_by, "workers"])

    disk_col = "disk_read_effective_mb_s" if "disk_read_effective_mb_s" in df.columns else "disk_read_mb_s"

    plots = [
        ("effective_steps_per_s", "steps/s", "Throughput (effective_steps_per_s)", "linear"),
        ("p50_batch_ms", "ms/batch", "Latency p50 (p50_batch_ms)", "log"),
        ("p99_batch_ms", "ms/batch", "Latency p99 (p99_batch_ms)", "log"),
        (disk_col, "MB/s", f"Disk read ({disk_col})", "linear"),
        ("decoded_image_mb_s", "MB/s", "Decoded image (decoded_image_mb_s)", "linear"),
        ("steps_per_cpu_core", "steps/core", "CPU efficiency (steps_per_cpu_core)", "linear"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 8.5), constrained_layout=True)
    for ax, (col, ylabel, title, yscale) in zip(axes.flatten(), plots):
        if col not in df.columns:
            ax.axis("off")
            ax.text(0.5, 0.5, f"missing: {col}", ha="center", va="center")
            continue
        sub = df.dropna(subset=[col])
        if sub.empty:
            ax.axis("off")
            ax.text(0.5, 0.5, f"no data: {col}", ha="center", va="center")
            continue

        for label, g in sub.groupby(label_by, sort=True):
            ax.plot(g["workers"], g[col], marker="o", linewidth=2, label=str(label))
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_yscale(yscale)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    fig.suptitle(suptitle, fontsize=12)
    _savefig(out_path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dirs",
        nargs="*",
        default=None,
        help="一个或多个 run 目录（包含 result.json）。不传则使用默认的 20260224 目录列表。",
    )
    ap.add_argument(
        "--out-dir",
        default="/home/haiz/Projects/VLA/RldsAndLerobot/exports/benchmarks/_plots/20260224_runset",
        help="图表与汇总表输出目录（绝对路径）。",
    )
    ap.add_argument(
        "--exclude-workers",
        default=None,
        help="排除某些 workers（逗号分隔），例如 '14,16'。用于让不同 run 的表格/曲线对齐。",
    )
    ap.add_argument(
        "--only-workers",
        default=None,
        help="只保留某些 workers（逗号分隔），例如 '4,8,12'。用于让子图“一行 3 个”更清晰。",
    )
    ap.add_argument(
        "--workers-per-row",
        default=None,
        help="子图每行最多放几个 workers（默认不换行）。例如 '2' 表示两列布局。",
    )
    ap.add_argument(
        "--scan-root",
        default=None,
        help="如果设置，则从该目录递归扫描所有 run（寻找 result.json），忽略默认目录列表。",
    )
    ap.add_argument(
        "--min-ts",
        default=None,
        help="只保留目录名前缀时间戳 >= 该值（格式：YYYYMMDD_HHMMSS，例如 20260224_015000）。",
    )
    ap.add_argument(
        "--min-time",
        default=None,
        help="只保留目录名前缀时间(当天 HHMMSS) >= 该值（例如 015000 表示 01:50:00）。",
    )
    ap.add_argument(
        "--four-up",
        action="store_true",
        help="额外输出四宫格(2x2)图：ep0000/ep0400 × (吞吐/延迟p99)。",
    )
    ap.add_argument(
        "--core-metrics-4up",
        action="store_true",
        help="用每个 run_dir 下的 core_metrics.json 画 2x2 四宫格（吞吐、p50、p99、磁盘读）。通常用于 images/profile 对齐对比。",
    )
    ap.add_argument(
        "--core-metrics-6up",
        action="store_true",
        help="用 core_metrics.json 画 2x3 六宫格（吞吐、p50、p99、磁盘读effective、decoded_image_mb_s、steps_per_cpu_core）。",
    )
    ap.add_argument(
        "--pie-time-breakdown",
        action="store_true",
        help="画时间占比饼图（按 workers 分列）。RLDS 若有 profile，会拆成 getnext/to_numpy/other；否则只有 first_batch vs iter_loop。",
    )
    ap.add_argument(
        "--pie-show-pct",
        action="store_true",
        help="饼图上显示百分比（默认不显示）。",
    )
    ap.add_argument(
        "--pie-include-first-batch",
        action="store_true",
        help="饼图中单独显示 first_batch 切片（默认不单独显示，会并入 other/iter_total）。",
    )
    ap.add_argument(
        "--pie-lerobot-profile",
        action="store_true",
        help="基于 LeRobot result.json 里的 best.profile 分段计时画饼图（fetch/extract/img_convert/collate/other）。适合 images/profile run。",
    )
    ap.add_argument(
        "--pie-rlds-profile",
        action="store_true",
        help="基于 RLDS result.json 里的 best.profile 分段计时画饼图（getnext/to_numpy/other）。",
    )
    ap.add_argument(
        "--bar-lerobot-profile-compare",
        action="store_true",
        help="把两个 LeRobot run 的 profile 分段做成柱状图对比（按 workers 分子图）。",
    )
    args = ap.parse_args()

    exclude_workers = _parse_exclude_workers_arg(args.exclude_workers)
    only_workers = _parse_only_workers_arg(args.only_workers)
    workers_per_row = int(args.workers_per_row) if args.workers_per_row is not None else None

    if args.scan_root:
        scan_root = Path(args.scan_root).resolve()
        run_dirs = _scan_run_dirs(scan_root)
    else:
        run_dirs = [Path(p).resolve() for p in (args.run_dirs or DEFAULT_RUN_DIRS)]

    out_dir = Path(args.out_dir).resolve()
    _ensure_dir(out_dir)

    # 保护：m2 lerobot 必须是 v2（避免把历史 raw 也算进去）
    filtered: List[Path] = []
    skipped: List[str] = []
    min_ts = args.min_ts
    min_time = int(args.min_time) if args.min_time is not None else None

    for p in run_dirs:
        # 时间过滤：根据目录名前缀的 YYYYMMDD_HHMMSS（若不存在则不过滤）
        p_name = p.name
        p_ts = p_name[:15] if re.match(r"^\d{8}_\d{6}", p_name[:15]) else None
        if min_ts and p_ts and p_ts < min_ts:
            continue
        if min_time is not None and p_ts:
            hhmmss = _ts_time_hhmmss(p_ts)
            if hhmmss is not None and hhmmss < min_time:
                continue

        rid = _parse_run_dir_name(p)
        if rid and rid.bench == "m2" and rid.backend == "lerobot" and "_v2" not in rid.suffix:
            skipped.append(str(p))
            continue
        filtered.append(p)
    run_dirs = filtered

    # pie time breakdown：优先级最高（只依赖 result.json，可选读取 core_metrics.json 做注释）
    if args.pie_time_breakdown:
        out_png = out_dir / "pie_time_breakdown.png"
        plot_time_breakdown_pies(
            run_dirs,
            out_path=out_png,
            suptitle="Time breakdown pie (parts only; RLDS: getnext/to_numpy/other)",
            show_pct=bool(args.pie_show_pct),
            include_first_batch_slice=bool(args.pie_include_first_batch),
            exclude_workers=exclude_workers,
            only_workers=only_workers,
            workers_per_row=workers_per_row,
        )
        (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
        if skipped:
            (out_dir / "skipped.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
        print(f"[OK] wrote: {out_dir}")
        return 0

    if args.pie_lerobot_profile:
        if len(run_dirs) != 1:
            raise RuntimeError("--pie-lerobot-profile 需要且仅需要 1 个 --run-dirs")
        out_png = out_dir / "pie_lerobot_profile_breakdown.png"
        plot_lerobot_profile_pies(
            run_dirs[0],
            out_path=out_png,
            suptitle=f"LeRobot profile breakdown | {run_dirs[0].name}",
            show_pct=bool(args.pie_show_pct),
            exclude_workers=exclude_workers,
            only_workers=only_workers,
            workers_per_row=workers_per_row,
        )
        (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
        print(f"[OK] wrote: {out_dir}")
        return 0

    if args.pie_rlds_profile:
        if len(run_dirs) != 1:
            raise RuntimeError("--pie-rlds-profile 需要且仅需要 1 个 --run-dirs")
        out_png = out_dir / "pie_rlds_profile_breakdown.png"
        plot_rlds_profile_pies(
            run_dirs[0],
            out_path=out_png,
            suptitle=f"RLDS profile breakdown | {run_dirs[0].name}",
            show_pct=bool(args.pie_show_pct),
            exclude_workers=exclude_workers,
            only_workers=only_workers,
            workers_per_row=workers_per_row,
        )
        (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
        print(f"[OK] wrote: {out_dir}")
        return 0

    if args.bar_lerobot_profile_compare:
        if len(run_dirs) != 2:
            raise RuntimeError("--bar-lerobot-profile-compare 需要且仅需要 2 个 --run-dirs")
        out_png = out_dir / "bar_lerobot_profile_compare.png"
        plot_lerobot_profile_bars_compare(
            run_dirs,
            out_path=out_png,
            suptitle="LeRobot profile compare (ms per batch)",
            exclude_workers=exclude_workers,
            only_workers=only_workers,
        )
        (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
        print(f"[OK] wrote: {out_dir}")
        return 0

    # core_metrics 4up/6up 模式：不依赖 result.json 的扁平化结构
    if args.core_metrics_4up or args.core_metrics_6up:
        core_dfs: List[pd.DataFrame] = []
        tags: List[str] = []
        for rd in run_dirs:
            raw, cdf = _load_core_metrics(rd)
            if exclude_workers and "workers" in cdf.columns:
                cdf = cdf[~cdf["workers"].astype(int).isin(exclude_workers)].copy()
            # label：优先用短名（LeRobot baseline / LeRobot framecacheRO / RLDS ...）
            backend = str(raw.get("backend") or "unknown")
            cdf["label"] = _pretty_label_for_run(rd, backend)
            core_dfs.append(cdf)
            # 尽量用目录名做 tag
            tags.append(Path(rd).name)

        # 若 label 重复（例如多次 cacheWRITE），对重复的那类用更短的时间戳后缀区分
        try:
            base_labels = [str(df_["label"].iloc[0]) for df_ in core_dfs if not df_.empty and "label" in df_.columns]
            counts: dict[str, int] = {}
            for lb in base_labels:
                counts[lb] = counts.get(lb, 0) + 1
            for rd, df_ in zip(run_dirs, core_dfs):
                if df_.empty or "label" not in df_.columns:
                    continue
                lb = str(df_["label"].iloc[0])
                if counts.get(lb, 0) > 1:
                    hhmmss = _run_dir_ts_hhmmss(rd)
                    df_["label"] = f"{lb} {hhmmss}" if hhmmss else f"{lb} {rd.name}"
        except Exception:
            pass

        if args.core_metrics_6up:
            out_png = out_dir / f"core_metrics_6up_{'_vs_'.join(tags[:2])}.png"
            short_out_png = out_dir / "core_metrics_6up.png"
            plot_core_metrics_6up(core_dfs, out_path=out_png, suptitle="core_metrics 6up", label_by="label")
            if out_png != short_out_png:
                plot_core_metrics_6up(core_dfs, out_path=short_out_png, suptitle="core_metrics 6up", label_by="label")
        else:
            out_png = out_dir / f"core_metrics_4up_{'_vs_'.join(tags[:2])}.png"
            # 文件名太长会难用：额外再写一个短名
            short_out_png = out_dir / "core_metrics_4up.png"

            plot_core_metrics_4up(
                core_dfs,
                out_path=out_png,
                suptitle="core_metrics 4up (throughput / p50 / p99 / disk read)",
                label_by="label",
            )
            if out_png != short_out_png:
                plot_core_metrics_4up(
                    core_dfs,
                    out_path=short_out_png,
                    suptitle="core_metrics 4up (throughput / p50 / p99 / disk read)",
                    label_by="label",
                )

        # 保存汇总表
        df_core = pd.concat(core_dfs, ignore_index=True)
        df_core.to_csv(out_dir / "core_metrics_flat.csv", index=False)
        (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
        if skipped:
            (out_dir / "skipped.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
        print(f"[OK] wrote: {out_dir}")
        return 0

    runs: List[RunId] = []
    all_rows: List[Dict[str, Any]] = []
    for rd in run_dirs:
        run, rows = load_and_flatten(rd)
        runs.append(run)
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    if df.empty:
        raise RuntimeError("没有解析到任何数据行（df 为空）。请检查 run 目录是否存在且包含 result.json。")

    # 保存 run 目录列表与汇总表
    (out_dir / "run_dirs.txt").write_text("\n".join([str(p) for p in run_dirs]) + "\n", encoding="utf-8")
    if skipped:
        (out_dir / "skipped.txt").write_text("\n".join(skipped) + "\n", encoding="utf-8")
    df.to_csv(out_dir / "benchmarks_flat.csv", index=False)

    # 统一生成“常用对比图”
    # - M1: steps_per_s + iter p50/p99
    # - M2: align steps_per_s + align ep p50/p99
    # - M3: iters_per_s + total p50/p99
    for bench in ["m1", "m2", "m3"]:
        for ep in sorted(df.loc[df["bench"] == bench, "ep"].dropna().unique().astype(int).tolist()):
            # throughput
            if bench == "m1":
                _plot_workers_vs(
                    df,
                    bench=bench,
                    ep=ep,
                    y_col="throughput_steps_per_s",
                    ylabel="steps/s",
                    title=f"{bench} throughput (steps/s) vs workers | ep{ep:04d}",
                    out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_throughput_steps_per_s.png",
                )
                # latency p50/p99 (ms)
                sub = df[(df["bench"] == bench) & (df["ep"] == ep) & (df["ok"] == True)].copy()  # noqa: E712
                if not sub.empty and "iter_p50_s" in sub.columns:
                    sub["iter_p50_ms"] = _sec_to_ms(sub["iter_p50_s"])
                    sub["iter_p99_ms"] = _sec_to_ms(sub["iter_p99_s"])
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="iter_p50_ms",
                        ylabel="ms",
                        title=f"{bench} iter latency p50 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_latency_iter_p50_ms.png",
                        y_scale="log" if (sub["iter_p50_ms"] > 0).all() else "linear",
                    )
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="iter_p99_ms",
                        ylabel="ms",
                        title=f"{bench} iter latency p99 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_latency_iter_p99_ms.png",
                        y_scale="log" if (sub["iter_p99_ms"] > 0).all() else "linear",
                    )
            elif bench == "m2":
                _plot_workers_vs(
                    df,
                    bench=bench,
                    ep=ep,
                    y_col="throughput_steps_per_s",
                    ylabel="steps/s",
                    title=f"{bench} align throughput (steps/s) vs workers | ep{ep:04d}",
                    out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_align_throughput_steps_per_s.png",
                )
                sub = df[(df["bench"] == bench) & (df["ep"] == ep) & (df["ok"] == True)].copy()  # noqa: E712
                if not sub.empty and "align_ep_p50_s" in sub.columns:
                    sub["align_ep_p50_ms"] = _sec_to_ms(sub["align_ep_p50_s"])
                    sub["align_ep_p99_ms"] = _sec_to_ms(sub["align_ep_p99_s"])
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="align_ep_p50_ms",
                        ylabel="ms/episode",
                        title=f"{bench} align episode latency p50 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_align_ep_p50_ms.png",
                        y_scale="log" if (sub["align_ep_p50_ms"] > 0).all() else "linear",
                    )
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="align_ep_p99_ms",
                        ylabel="ms/episode",
                        title=f"{bench} align episode latency p99 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_align_ep_p99_ms.png",
                        y_scale="log" if (sub["align_ep_p99_ms"] > 0).all() else "linear",
                    )
            else:  # m3
                _plot_workers_vs(
                    df,
                    bench=bench,
                    ep=ep,
                    y_col="throughput_iters_per_s",
                    ylabel="iters/s",
                    title=f"{bench} throughput (iters/s) vs workers | ep{ep:04d}",
                    out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_throughput_iters_per_s.png",
                )
                sub = df[(df["bench"] == bench) & (df["ep"] == ep) & (df["ok"] == True)].copy()  # noqa: E712
                if not sub.empty and "total_p50_s" in sub.columns:
                    sub["total_p50_ms"] = _sec_to_ms(sub["total_p50_s"])
                    sub["total_p99_ms"] = _sec_to_ms(sub["total_p99_s"])
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="total_p50_ms",
                        ylabel="ms/iter",
                        title=f"{bench} total latency p50 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_latency_total_p50_ms.png",
                        y_scale="log" if (sub["total_p50_ms"] > 0).all() else "linear",
                    )
                    _plot_workers_vs(
                        sub,
                        bench=bench,
                        ep=ep,
                        y_col="total_p99_ms",
                        ylabel="ms/iter",
                        title=f"{bench} total latency p99 (ms) vs workers | ep{ep:04d}",
                        out_path=out_dir / f"20260224_{bench}_ep{ep:04d}_latency_total_p99_ms.png",
                        y_scale="log" if (sub["total_p99_ms"] > 0).all() else "linear",
                    )

    # 额外：导出一个“最优 workers”摘要表（每个 run/backend/ep 取吞吐最大的一行）
    summary_rows: List[pd.DataFrame] = []
    for (bench, backend, ep), g in df[df["ok"] == True].groupby(["bench", "backend", "ep"]):  # noqa: E712
        g2 = g.copy()
        # 选择吞吐字段
        if bench == "m1":
            key = "throughput_steps_per_s"
        elif bench == "m2":
            key = "throughput_steps_per_s"
        else:
            key = "throughput_iters_per_s"
        g2 = g2.dropna(subset=[key, "workers"])
        if g2.empty:
            continue
        best = g2.loc[g2[key].idxmax()]
        summary_rows.append(best.to_frame().T)
    if summary_rows:
        summary = pd.concat(summary_rows, ignore_index=True)
        summary.to_csv(out_dir / "summary_best_by_throughput.csv", index=False)

    # 四宫格图（每个 bench 一张）
    if args.four_up:
        benches = sorted(df["bench"].dropna().unique().tolist())
        # 取一个 tag 方便命名
        min_time_tag = ""
        if args.min_ts:
            min_time_tag = f"after_{args.min_ts}"
        elif args.min_time:
            min_time_tag = f"after_{args.min_time}"
        else:
            min_time_tag = "four_up"

        for bench in benches:
            out_png = out_dir / f"20260224_{min_time_tag}_{bench}_4up.png"
            plot_four_up(
                df,
                bench=str(bench),
                out_path=out_png,
                suptitle=f"{bench} | {min_time_tag} | 2x2: ep0000/ep0400 × (throughput/latency p99)",
            )

    print(f"[OK] wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


