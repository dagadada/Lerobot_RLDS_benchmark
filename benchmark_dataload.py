from __future__ import annotations

import argparse
import math
import os
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _now_s() -> float:
    return time.perf_counter()


_LOG_ONCE_KEYS: set[tuple[Any, ...]] = set()


def _log(*parts: Any) -> None:
    """
    所有“过程日志”统一写到 stderr，确保 stdout 仍然是纯 JSON（便于脚本解析/落盘）。
    """
    try:
        print(*parts, file=sys.stderr, flush=True)
    except Exception:
        # 极端情况下（例如 stderr 被关闭），直接忽略日志，不影响 benchmark 结果输出
        pass


def _log_once(key: tuple[Any, ...], *parts: Any) -> None:
    if key in _LOG_ONCE_KEYS:
        return
    _LOG_ONCE_KEYS.add(key)
    _log(*parts)


def _log_lines_once(key: tuple[Any, ...], lines: list[str]) -> None:
    """
    和 `_log_once` 类似，但会把多条日志按“每行一条”输出（更接近 Rldsdtaloader.py 的风格）。
    """
    if key in _LOG_ONCE_KEYS:
        return
    _LOG_ONCE_KEYS.add(key)
    for line in lines:
        _log(str(line))


def _maxrss_mb() -> float | None:
    """
    Linux: ru_maxrss 单位通常是 KB。
    返回 MB；若不可用返回 None。
    """
    try:
        import resource

        kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return kb / 1024.0
    except Exception:
        return None


def _tensor_to_numpy(x):
    # torch.Tensor（可选）
    try:
        import torch  # type: ignore

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return x


def _chw_float01_to_uint8_hwc(x):
    """
    LeRobot 常见图像：float32 CHW, [0,1]
    benchmark 为了和 RLDS（uint8 HWC）尽量对齐，这里做一次轻量转换。
    """
    import numpy as np  # type: ignore

    arr = _tensor_to_numpy(x)
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"expect 3D CHW image, got shape={arr.shape}")
    arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return arr


def _short_hash8(s: str) -> str:
    try:
        import hashlib

        return hashlib.sha1((s or "").encode("utf-8", errors="ignore")).hexdigest()[:8]
    except Exception:
        return "00000000"


def _dataset_tag_for_cache(dataset_root: Path) -> str:
    # 避免同名目录冲突：追加 abs path hash
    try:
        p = str(dataset_root.absolute())
    except Exception:
        p = str(dataset_root)
    name = (dataset_root.name or "dataset").replace("/", "_")
    return f"{name}_{_short_hash8(p)}"


def _decoded_frame_cache_path(
    *,
    cache_dir: str,
    backend: str,
    dataset_root: Path,
    cam_key: str,
    frame_index: int,
    ext: str = "npy",
) -> Path:
    """
    单帧图像 cache 路径（shard 避免一个目录塞太多文件）：
      {cache_dir}/decoded_cache_v1/{backend}/{dataset_tag}/{cam_key}/{shard}/{frame_index}.{ext}
    """
    root = Path(str(cache_dir)).expanduser().absolute()
    dataset_tag = _dataset_tag_for_cache(dataset_root)
    shard = f"{int(frame_index) // 1000:06d}"
    return root / "decoded_cache_v1" / str(backend) / dataset_tag / str(cam_key) / shard / f"{int(frame_index):09d}.{ext}"


def _atomic_save_npy(path: Path, arr) -> None:
    """
    原子写入 .npy：避免多 worker 并发写导致半写文件被读取。
    """
    import numpy as np  # type: ignore

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{int(time.time() * 1e6)}")
    try:
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(arr), allow_pickle=False)
            try:
                f.flush()
                os.fsync(f.fileno())
            except Exception:
                pass
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass


@dataclass(frozen=True)
class BenchConfig:
    # common
    start_episode: int
    num_episodes: int
    max_steps: int
    images: bool
    warmup: int
    repeats: int

    # lerobot
    lerobot_data_root: str
    lerobot_chunk_id: int

    # rlds
    rlds_dataset_dir: str
    # 有些自建 RLDS 数据集在生成/分片时会打乱 episode 顺序，导致 ds.skip/take 取到的并不是 episode_index 对应的那条。
    # 如果你的 RLDS episode_metadata.file_path 指向形如 .../episode_000123.parquet，
    # 可开启该选项，按 file_path 解析出的 episode id 来选择 [start_episode, start_episode+num_episodes)。
    rlds_index_by_file_path: bool


def _parse_int_list(s: str) -> list[int]:
    s = (s or "").strip()
    if not s:
        return []
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _percentile(sorted_xs: list[float], q: float) -> float | None:
    """
    q in [0, 100]
    线性插值 percentile（稳定、无依赖）。
    """
    if not sorted_xs:
        return None
    if q <= 0:
        return float(sorted_xs[0])
    if q >= 100:
        return float(sorted_xs[-1])
    k = (len(sorted_xs) - 1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_xs[int(k)])
    d0 = sorted_xs[int(f)] * (c - k)
    d1 = sorted_xs[int(c)] * (k - f)
    return float(d0 + d1)


def _summarize_times_s(times_s: list[float]) -> dict[str, Any]:
    if not times_s:
        return {
            "count": 0,
            "mean_s": None,
            "std_s": None,
            "p50_s": None,
            "p90_s": None,
            "p99_s": None,
            "min_s": None,
            "max_s": None,
        }
    xs = [float(x) for x in times_s if x is not None and x >= 0]
    xs_sorted = sorted(xs)
    mean = statistics.fmean(xs_sorted) if xs_sorted else None
    std = statistics.pstdev(xs_sorted) if len(xs_sorted) >= 2 else 0.0
    return {
        "count": int(len(xs_sorted)),
        "mean_s": float(mean) if mean is not None else None,
        "std_s": float(std) if std is not None else None,
        "p50_s": _percentile(xs_sorted, 50),
        "p90_s": _percentile(xs_sorted, 90),
        "p99_s": _percentile(xs_sorted, 99),
        "min_s": float(xs_sorted[0]),
        "max_s": float(xs_sorted[-1]),
    }


def _read_proc_self_io() -> dict[str, int] | None:
    """
    Linux: /proc/self/io 里有 read_bytes / write_bytes（不含 page cache 命中等），足够做趋势对比。
    返回 None 表示不可用（非 Linux / 权限受限）。
    """
    p = Path("/proc/self/io")
    if not p.exists():
        return None
    try:
        out: dict[str, int] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            try:
                out[k] = int(v)
            except Exception:
                continue
        return out
    except Exception:
        return None


def _proc_cpu_time_s() -> float:
    """
    进程 CPU 时间（user+sys）秒。
    """
    t = os.times()
    return float(t.user + t.system)


@dataclass
class _RunResources:
    wall_s: float
    cpu_time_s: float
    maxrss_mb: float | None
    proc_io0: dict[str, int] | None
    proc_io1: dict[str, int] | None


def _resource_snapshot_start() -> tuple[float, float, float | None, dict[str, int] | None]:
    return (_now_s(), _proc_cpu_time_s(), _maxrss_mb(), _read_proc_self_io())


def _resource_snapshot_end(t0_wall: float, t0_cpu: float, io0: dict[str, int] | None) -> _RunResources:
    t1_wall = _now_s()
    t1_cpu = _proc_cpu_time_s()
    io1 = _read_proc_self_io()
    return _RunResources(
        wall_s=float(t1_wall - t0_wall),
        cpu_time_s=float(t1_cpu - t0_cpu),
        maxrss_mb=_maxrss_mb(),
        proc_io0=io0,
        proc_io1=io1,
    )


def _summarize_resources(res: _RunResources) -> dict[str, Any]:
    cpu_pct_1core = (res.cpu_time_s / res.wall_s * 100.0) if res.wall_s > 0 else None
    ncpu = os.cpu_count() or 1
    cpu_pct_all = (cpu_pct_1core / float(ncpu)) if cpu_pct_1core is not None else None
    disk = None
    if res.proc_io0 is not None and res.proc_io1 is not None and res.wall_s > 0:
        # /proc/self/io:
        # - read_bytes/write_bytes: 真实触达底层存储的字节数（page cache 命中不会增加，适合“盘带宽”口径）
        # - rchar/wchar: read()/write() 系统调用返回的字节数（包含 page cache 命中，更接近“应用读写量”口径）
        rb0 = int(res.proc_io0.get("read_bytes", 0))
        rb1 = int(res.proc_io1.get("read_bytes", 0))
        wb0 = int(res.proc_io0.get("write_bytes", 0))
        wb1 = int(res.proc_io1.get("write_bytes", 0))
        rc0 = int(res.proc_io0.get("rchar", 0))
        rc1 = int(res.proc_io1.get("rchar", 0))
        wc0 = int(res.proc_io0.get("wchar", 0))
        wc1 = int(res.proc_io1.get("wchar", 0))
        syscr0 = int(res.proc_io0.get("syscr", 0))
        syscr1 = int(res.proc_io1.get("syscr", 0))
        syscw0 = int(res.proc_io0.get("syscw", 0))
        syscw1 = int(res.proc_io1.get("syscw", 0))
        disk = {
            # 口径 A：真实落盘 I/O（可能为 0：比如 page cache 命中，或 I/O 发生在子进程/worker）
            "read_mb_s": float((rb1 - rb0) / (1024.0 * 1024.0) / res.wall_s),
            "write_mb_s": float((wb1 - wb0) / (1024.0 * 1024.0) / res.wall_s),
            "read_mb": float((rb1 - rb0) / (1024.0 * 1024.0)),
            "write_mb": float((wb1 - wb0) / (1024.0 * 1024.0)),
            # 口径 B：应用层 read()/write() 字节量（包含 page cache 命中，更适合“读取/解码负载规模”趋势）
            "rchar_mb_s": float((rc1 - rc0) / (1024.0 * 1024.0) / res.wall_s),
            "wchar_mb_s": float((wc1 - wc0) / (1024.0 * 1024.0) / res.wall_s),
            "rchar_mb": float((rc1 - rc0) / (1024.0 * 1024.0)),
            "wchar_mb": float((wc1 - wc0) / (1024.0 * 1024.0)),
            "syscr": int(syscr1 - syscr0),
            "syscw": int(syscw1 - syscw0),
            "scope": "proc_self",
        }
    return {
        "maxrss_mb": res.maxrss_mb,
        "cpu_pct_1core_avg": cpu_pct_1core,
        "cpu_pct_allcores_avg": cpu_pct_all,
        "cpu_count": int(ncpu),
        "disk": disk,
    }


def _run_iter_benchmark(
    *,
    make_iterator,
    iters: int,
    warmup: int,
    repeats: int,
    batch_meta_fn=None,
    reuse_iterator_across_repeats: bool = False,
) -> dict[str, Any]:
    """
    make_iterator(): 返回一个可反复 next() 的 iterator，每个 next() 产出一个 batch。
    计时只覆盖 next() 本身（M1：loader-only），更复杂的 M3 会在外层拆分 data/align/compute。
    """
    reps_out: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    it = None
    if bool(reuse_iterator_across_repeats):
        it = make_iterator()

    for rep in range(max(1, int(repeats))):
        if it is None:
            it = make_iterator()

        # first batch latency（包括 worker 启动/graph warm 等）
        # - 若复用 iterator，则只在 rep=0 统计 first_batch（否则已经不再是“冷启动 first batch”语义）
        first_s = None
        res_first = None
        first_meta = None
        if (not bool(reuse_iterator_across_repeats)) or int(rep) == 0:
            _log(f"[BENCH] rep={rep} fetching first batch ...")
            t_first0, cpu0, _, io0 = _resource_snapshot_start()
            t0 = _now_s()
            first_batch = next(it)
            first_s = float(_now_s() - t0)
            _log(f"[BENCH] rep={rep} first batch done, first_batch_s={first_s:.3f}")
            res_first = _resource_snapshot_end(t_first0, cpu0, io0)
            if batch_meta_fn is not None:
                try:
                    first_meta = batch_meta_fn(first_batch)
                except Exception:
                    first_meta = None
        else:
            # 仍推进 1 个 batch，保持各 repeat 的 warmup/iters 对齐（否则 rep1 会“少取一次”）
            _ = next(it)

        # warmup（不计入统计）
        if int(warmup) > 0:
            _log(f"[BENCH] rep={rep} warmup={int(warmup)} iters ...")
        for _i in range(max(0, int(warmup))):
            _ = next(it)

        # measured
        if hasattr(it, "profile_mark_measured_start"):
            try:
                it.profile_mark_measured_start()  # type: ignore[attr-defined]
            except Exception:
                pass
        _log(f"[BENCH] rep={rep} measured iters={int(iters)} ...")
        times: list[float] = []
        t_run0, cpu_run0, _, io_run0 = _resource_snapshot_start()
        for _i in range(max(0, int(iters))):
            t1 = _now_s()
            _ = next(it)
            times.append(_now_s() - t1)
        res_run = _resource_snapshot_end(t_run0, cpu_run0, io_run0)
        _log(f"[BENCH] rep={rep} measured done")

        profile = None
        if hasattr(it, "profile_report_measured"):
            try:
                profile = it.profile_report_measured()  # type: ignore[attr-defined]
            except Exception:
                profile = None

        rep_out = {
            "rep": int(rep),
            "first_batch_s": float(first_s) if first_s is not None else None,
            "first_batch_resources": _summarize_resources(res_first) if res_first is not None else None,
            "first_batch_meta": first_meta,
            "iter_time_s": _summarize_times_s(times),
            "run_resources": _summarize_resources(res_run),
            "profile": profile,
        }
        if bool(reuse_iterator_across_repeats):
            rep_out["note"] = "reused_iterator_across_repeats"

        reps_out.append(rep_out)
        if best is None:
            best = rep_out
        else:
            b0 = float(best["iter_time_s"]["mean_s"] or 1e30)
            b1 = float(rep_out["iter_time_s"]["mean_s"] or 1e30)
            if b1 < b0:
                best = rep_out

        if not bool(reuse_iterator_across_repeats):
            it = None

    return {"repeats": reps_out, "best": best}


def _safe_slug(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    out = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        elif ch.isspace():
            out.append("_")
        else:
            out.append("_")
    return "".join(out).strip("_")


def _flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (d or {}).items():
        kk = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, dict):
            out.update(_flatten_dict(v, kk))
        else:
            out[kk] = v
    return out


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, obj: Any) -> None:
    _write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    _write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        _write_text(path, "")
        return
    # 统一列集合（按字典序，保证可 diff）
    cols = sorted({k for r in rows for k in r.keys()})

    def esc(x: Any) -> str:
        if x is None:
            return ""
        s = str(x)
        if any(c in s for c in [",", "\"", "\n", "\r"]):
            s = "\"" + s.replace("\"", "\"\"") + "\""
        return s

    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(esc(r.get(c, "")) for c in cols))
    _write_text(path, "\n".join(lines) + "\n")


def save_benchmark_outputs(*, out_obj: dict[str, Any], save_root: str, run_name: str) -> dict[str, Any]:
    """
    把输出落盘，便于后续做多 run 对比与画曲线。
    目录结构：
      {save_root}/{bench}/{backend}/{YYYYmmdd_HHMMSS}_{run_name}/
        - result.json                # 完整输出（和 stdout 同）
        - meta.json                  # 环境信息
        - by_workers.jsonl           # 每个 workers 一行（主要给曲线）
        - by_workers.csv             # 同上（方便 pandas）
    """
    bench = str(out_obj.get("bench", "unknown"))
    backend = str(out_obj.get("backend", out_obj.get("results", {}).get("backend", "unknown")))
    ts = time.strftime("%Y%m%d_%H%M%S")
    tag = _safe_slug(run_name) or "run"
    run_dir = (Path(save_root) / bench / backend / f"{ts}_{tag}").absolute()
    run_dir.mkdir(parents=True, exist_ok=True)

    _write_json(run_dir / "result.json", out_obj)
    meta = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }
    _write_json(run_dir / "meta.json", meta)

    # 抽取 scaling 数据（by_workers）
    rows: list[dict[str, Any]] = []
    res = out_obj.get("results", {})
    if isinstance(res, dict):
        # legacy：没有 by_workers（episode-level），不写
        # m1/m3：res.by_workers
        if isinstance(res.get("by_workers"), list):
            for item in res["by_workers"]:
                if not isinstance(item, dict):
                    continue
                row = {
                    "bench": bench,
                    "backend": backend,
                    "workers": item.get("workers"),
                    "ok": item.get("ok"),
                }
                row.update(_flatten_dict({k: v for k, v in item.items() if k not in ("repeats",)}))
                rows.append(row)
        # m2：res.align.by_workers（dump+align）
        elif isinstance(res.get("align"), dict) and isinstance(res["align"].get("by_workers"), list):
            for item in res["align"]["by_workers"]:
                if not isinstance(item, dict):
                    continue
                row = {
                    "bench": bench,
                    "backend": backend,
                    "workers": item.get("workers"),
                    "ok": item.get("ok"),
                }
                row.update(_flatten_dict({k: v for k, v in item.items()}))
                rows.append(row)

    if rows:
        _write_jsonl(run_dir / "by_workers.jsonl", rows)
        _write_csv(run_dir / "by_workers.csv", rows)

    # core metrics（最终口径）单独落一份，便于作图脚本直接读取
    cm = out_obj.get("core_metrics")
    if isinstance(cm, dict):
        _write_json(run_dir / "core_metrics.json", cm)

    return {"ok": True, "run_dir": str(run_dir), "files": sorted([p.name for p in run_dir.iterdir()])}


def _compute_core_metrics_for_workers(*, bench: str, backend: str, cfg: dict[str, Any], by_workers: list[dict[str, Any]]) -> dict[str, Any]:
    """
    最终口径（5 个核心指标，step-level + multi-cam）：
      1) Effective Steps/s（E2E 吞吐）
      2) P50/P99 Batch Latency + Tail Ratio
      3) Steps/s per CPU Core
      4) Scaling@8
      5) I/O Bandwidth（decoded 图像 MB/s + 进程 disk read MB/s）
         注：disk read 同时给出两种口径：
           - disk_read_mb_s: /proc/self/io.read_bytes（真实落盘 I/O；page cache 命中或 I/O 在子进程时可能为 0）
           - disk_rchar_mb_s: /proc/self/io.rchar（应用层 read() 字节量；包含 page cache 命中，更适合看“读取负载规模”趋势）
    """
    batch_size = int(cfg.get("batch_size", 1))

    def get_steps_per_s(item: dict[str, Any]) -> float | None:
        if bench == "m3":
            itps = item.get("throughput", {}).get("iters_per_s")
            return (float(itps) * float(batch_size)) if itps is not None else None
        if bench == "m1":
            sps = item.get("throughput", {}).get("steps_per_s")
            return float(sps) if sps is not None else None
        return None

    # per workers metrics
    points: list[dict[str, Any]] = []
    t0_sps = None
    t8_sps = None
    for item in by_workers:
        if not isinstance(item, dict) or not bool(item.get("ok", False)):
            continue
        w = item.get("workers")
        steps_s = get_steps_per_s(item)

        # latency：优先用 total_time（m3），其次 iter_time（m1）
        lat = item.get("best", {}).get("total_time_s") if bench == "m3" else item.get("best", {}).get("iter_time_s")
        p50_s = lat.get("p50_s") if isinstance(lat, dict) else None
        p99_s = lat.get("p99_s") if isinstance(lat, dict) else None
        tail_ratio = (float(p99_s) / float(p50_s)) if p50_s and p99_s and float(p50_s) > 0 else None

        # cpu cores used（平均）：cpu_pct_1core_avg / 100
        rr = item.get("best", {}).get("run_resources") or {}
        cpu_pct_1core = rr.get("cpu_pct_1core_avg")
        cores_used = (float(cpu_pct_1core) / 100.0) if cpu_pct_1core is not None else None
        steps_per_core = (float(steps_s) / float(cores_used)) if steps_s is not None and cores_used and cores_used > 0 else None

        # decoded image bandwidth
        meta = item.get("best", {}).get("first_batch_meta") or {}
        bps_img = meta.get("bytes_per_step_images")
        decoded_mb_s = None
        if steps_s is not None and bps_img is not None:
            try:
                decoded_mb_s = float(steps_s) * (float(bps_img) / (1024.0 * 1024.0))
            except Exception:
                decoded_mb_s = None

        disk = rr.get("disk") if isinstance(rr, dict) else None
        disk_read_mb_s = disk.get("read_mb_s") if isinstance(disk, dict) else None
        disk_rchar_mb_s = disk.get("rchar_mb_s") if isinstance(disk, dict) else None
        # “有效读带宽”：优先真实落盘 read_bytes；若为 0/None，则退化为 rchar（更符合直觉，避免图表全 0）
        disk_read_effective_mb_s = None
        try:
            if disk_read_mb_s is not None and float(disk_read_mb_s) > 0:
                disk_read_effective_mb_s = float(disk_read_mb_s)
            elif disk_rchar_mb_s is not None:
                disk_read_effective_mb_s = float(disk_rchar_mb_s)
        except Exception:
            disk_read_effective_mb_s = None

        points.append(
            {
                "workers": w,
                "effective_steps_per_s": steps_s,
                "p50_batch_ms": (float(p50_s) * 1000.0) if p50_s is not None else None,
                "p99_batch_ms": (float(p99_s) * 1000.0) if p99_s is not None else None,
                "tail_ratio_p99_p50": tail_ratio,
                "steps_per_cpu_core": steps_per_core,
                "decoded_image_mb_s": decoded_mb_s,
                "disk_read_mb_s": disk_read_mb_s,
                "disk_rchar_mb_s": disk_rchar_mb_s,
                "disk_read_effective_mb_s": disk_read_effective_mb_s,
                "num_cams": meta.get("num_cams"),
            }
        )

        if int(w) == 0:
            t0_sps = steps_s
        if int(w) == 8:
            t8_sps = steps_s

    scaling_at_8 = (float(t8_sps) / float(t0_sps)) if t0_sps and t8_sps and float(t0_sps) > 0 else None

    return {
        "bench": bench,
        "backend": backend,
        "scaling_at_8": scaling_at_8,
        "points": points,
    }


def _load_lerobot_info_json(dataset_root: Path) -> dict[str, Any]:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"找不到 {info_path}（确认 --lerobot-data-root 是 LeRobot 数据集根目录）")
    return json.loads(info_path.read_text(encoding="utf-8"))


def _episode_range_for_chunk(*, chunk_id: int, chunk_size: int, total_episodes: int) -> list[int]:
    start = chunk_id * chunk_size
    end = min((chunk_id + 1) * chunk_size, total_episodes)
    if start >= total_episodes:
        raise ValueError(
            f"chunk_id={chunk_id} 超出范围：total_episodes={total_episodes}, chunk_size={chunk_size} "
            f"-> 最大 chunk_id={max(0, (total_episodes - 1) // chunk_size)}"
        )
    return list(range(start, end))


def bench_lerobot(cfg: BenchConfig) -> dict[str, Any]:
    """
    基准：按 LeRobot 官方提供的 episode_data_index 定位 episode 的 frame 索引范围 [from,to)，
    然后每条 episode 读取前 max_steps 帧（不足就以实际为准）。

    说明：
    - cfg.images=True  -> 走 dataset[idx]（会从视频抽帧解码，语义完整但更慢）
    - cfg.images=False -> 走 dataset.hf_dataset[idx]（只读张量字段，避免触发视频解码）
    """
    try:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
        except Exception:  # pragma: no cover
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    except ModuleNotFoundError as e:  # pragma: no cover
        return {"ok": False, "error": f"未安装 lerobot: {e}"}

    dataset_root = Path(cfg.lerobot_data_root)
    info = _load_lerobot_info_json(dataset_root)
    chunk_size = int(info.get("chunks_size", 1000))
    total_episodes = int(info["total_episodes"])
    chunk_episodes = _episode_range_for_chunk(
        chunk_id=int(cfg.lerobot_chunk_id),
        chunk_size=chunk_size,
        total_episodes=total_episodes,
    )

    # 只在 chunk 内取一个窗口（便于对齐 RLDS 的 episode id）
    win_start = int(cfg.start_episode)
    win_end = int(cfg.start_episode) + int(cfg.num_episodes)
    target_eps = [e for e in chunk_episodes if win_start <= e < win_end]
    if not target_eps:
        return {
            "ok": False,
            "error": f"LeRobot: target episodes 为空（chunk_id={cfg.lerobot_chunk_id}, range={win_start}..{win_end-1}）",
        }

    dataset = LeRobotDataset(str(dataset_root), episodes=chunk_episodes)

    img_keys = [
        "observation.images.exterior_image_1_left",
        "observation.images.exterior_image_2_left",
        "observation.images.wrist_image_left",
    ]
    _log_once(
        ("bench_lerobot_legacy", str(dataset_root), int(cfg.lerobot_chunk_id), int(cfg.start_episode), int(cfg.num_episodes), int(cfg.max_steps), bool(cfg.images)),
        f"[LEROBOT] (legacy) data_root={dataset_root} chunk_id={int(cfg.lerobot_chunk_id)} "
        f"chunk_episode_range=[{chunk_episodes[0]},{chunk_episodes[-1]}] "
        f"target_episode_range=[{win_start},{win_end-1}] target_eps={len(target_eps)} "
        f"images={bool(cfg.images)} max_steps={int(cfg.max_steps)} "
        f"read_mode={'__getitem__(decode_video)' if bool(cfg.images) else 'hf_dataset(no_video_decode)'} "
        f"image_keys={img_keys if bool(cfg.images) else []}",
    )

    def run_once() -> dict[str, Any]:
        t0 = _now_s()
        taken = 0

        if not hasattr(dataset, "episode_data_index"):
            raise RuntimeError("LeRobotDataset 缺少 episode_data_index，无法按官方方式做 episode-level 读取。")
        if (not cfg.images) and not hasattr(dataset, "hf_dataset"):
            raise RuntimeError("LeRobotDataset 缺少 hf_dataset，无法在 images=False 时避免视频解码。")

        for ep in target_eps:
            ep = int(ep)
            from_idx = int(_tensor_to_numpy(dataset.episode_data_index["from"][ep]).item())
            to_idx = int(_tensor_to_numpy(dataset.episode_data_index["to"][ep]).item())
            end_idx = min(to_idx, from_idx + int(cfg.max_steps))
            if end_idx <= from_idx:
                continue

            for idx in range(from_idx, end_idx):
                s = dataset[idx] if cfg.images else dataset.hf_dataset[idx]
                ep2 = int(_tensor_to_numpy(s["episode_index"]).item())
                if ep2 != ep:
                    raise RuntimeError(
                        f"episode_data_index 不一致：expected ep={ep} but got ep={ep2} at idx={idx} "
                        f"(from={from_idx}, to={to_idx})"
                    )

                # 触发实际读取/转换（尽量接近训练时会做的事情）
                _ = _tensor_to_numpy(s["action"])
                _ = _tensor_to_numpy(s["observation.state"])
                _ = _tensor_to_numpy(s.get("timestamp", 0))
                if cfg.images:
                    for k in img_keys:
                        if k in s:
                            _ = _chw_float01_to_uint8_hwc(s[k])

                taken += 1

        dt = _now_s() - t0
        return {
            "time_s": dt,
            "taken_frames": int(taken),
            "episodes": int(len(target_eps)),
        }

    # warmup
    for _ in range(max(0, int(cfg.warmup))):
        _ = run_once()

    runs = [run_once() for _ in range(max(1, int(cfg.repeats)))]
    best = min(runs, key=lambda r: r["time_s"])

    steps = int(best["taken_frames"])
    dt = float(best["time_s"])
    return {
        "ok": True,
        "name": "lerobot",
        "episodes_range": [int(target_eps[0]), int(target_eps[-1])],
        "episodes": int(best["episodes"]),
        "max_steps": int(cfg.max_steps),
        "images": bool(cfg.images),
        "best_time_s": dt,
        "best_frames": steps,
        "best_frames_per_s": (steps / dt) if dt > 0 else None,
        "best_episodes_per_s": (int(best["episodes"]) / dt) if dt > 0 else None,
        "maxrss_mb": _maxrss_mb(),
        "all_runs": runs,
        "note": "LeRobot 为 episode-level 读取（episode_data_index 定位）；images=True 时仍会触发视频抽帧解码。",
    }


def bench_rlds(cfg: BenchConfig) -> dict[str, Any]:
    """
    基准：从 TFDS RLDS dataset 按 episode-level 迭代，读取 episode [start_episode, start_episode+num_episodes)
    每条 episode 读取 max_steps 步（不足就以实际为准）。
    """
    try:
        import tensorflow_datasets as tfds  # type: ignore
    except ModuleNotFoundError as e:  # pragma: no cover
        return {"ok": False, "error": f"未安装 tensorflow_datasets: {e}"}

    dataset_dir = cfg.rlds_dataset_dir
    builder = tfds.builder_from_directory(dataset_dir)
    ds_all = builder.as_dataset(split="train")

    # 预先解析出要读的 episode（避免每次 run_once 都重复找一遍）
    selected_eps = None
    rlds_index_mode = "positional"
    if bool(getattr(cfg, "rlds_index_by_file_path", False)):
        rlds_index_mode = "file_path"
        try:
            import re
            import tensorflow as tf  # type: ignore
        except ModuleNotFoundError as e:  # pragma: no cover
            return {"ok": False, "error": f"缺少依赖（rlds_index_by_file_path 需要 tensorflow+re）: {e}"}

        pat = re.compile(r"episode_(\d+)\.parquet$")
        want0 = int(cfg.start_episode)
        want1 = int(cfg.start_episode) + int(cfg.num_episodes)
        want = set(range(want0, want1))
        found: list[tuple[int, Any]] = []

        def _extract_ep_id_from_file_path(ep) -> int | None:
            try:
                md = ep.get("episode_metadata", None)
                if md is None:
                    return None
                fp = md.get("file_path", None)
                if fp is None:
                    return None
                # fp: tf.Tensor(dtype=string)
                if isinstance(fp, tf.Tensor):
                    s = fp.numpy()
                else:
                    s = fp
                if isinstance(s, (bytes, bytearray)):
                    s = s.decode("utf-8", errors="replace")
                s = str(s)
                m = pat.search(s)
                if not m:
                    return None
                return int(m.group(1))
            except Exception:
                return None

        # 注意：这里会遍历 ds_all，直到找到全部 want episodes（chunk-000 1000 条通常很快）
        for ep in ds_all:
            ep_id = _extract_ep_id_from_file_path(ep)
            if ep_id is None:
                continue
            if ep_id in want:
                found.append((int(ep_id), ep))
                if len(found) >= len(want):
                    break

        if len(found) < len(want):
            return {
                "ok": False,
                "error": (
                    f"RLDS: 通过 episode_metadata.file_path 未能找到足够 episode。"
                    f"want=[{want0}..{want1-1}] found={len(found)}/{len(want)}. "
                    f"请确认该 RLDS 是否确实把源 parquet 路径写进了 episode_metadata.file_path。"
                ),
            }

        found.sort(key=lambda x: x[0])
        selected_eps = [ep for _, ep in found]

    # positional（默认）：保持原逻辑
    ds = ds_all
    if (selected_eps is None) and cfg.start_episode > 0:
        ds = ds.skip(int(cfg.start_episode))

    image_obs_keys = ["wrist_image_left", "exterior_image_1_left", "exterior_image_2_left"]
    vector_obs_keys = ["cartesian_position", "joint_position", "gripper_position"]

    def run_once() -> dict[str, Any]:
        t0 = _now_s()
        eps = 0
        steps = 0
        it = selected_eps if selected_eps is not None else ds.take(int(cfg.num_episodes))
        for ep in it:
            step_ds = ep["steps"].take(int(cfg.max_steps))
            for step in step_ds:
                # 触发实际读取/转换
                _ = step["action"].numpy()
                _ = step["reward"].numpy()
                _ = step["discount"].numpy()
                _ = step["is_first"].numpy()
                _ = step["is_last"].numpy()
                _ = step["is_terminal"].numpy()
                _ = step["language_instruction"].numpy()
                obs = step["observation"]
                for k in vector_obs_keys:
                    if k in obs:
                        _ = obs[k].numpy()
                if cfg.images:
                    for k in image_obs_keys:
                        if k in obs:
                            _ = obs[k].numpy()  # uint8 HWC
                steps += 1
            eps += 1
        dt = _now_s() - t0
        return {"time_s": dt, "episodes": int(eps), "taken_steps": int(steps)}

    # warmup
    for _ in range(max(0, int(cfg.warmup))):
        _ = run_once()

    runs = [run_once() for _ in range(max(1, int(cfg.repeats)))]
    best = min(runs, key=lambda r: r["time_s"])

    steps = int(best["taken_steps"])
    dt = float(best["time_s"])
    return {
        "ok": True,
        "name": "rlds",
        "index_mode": rlds_index_mode,
        "episodes_range": [int(cfg.start_episode), int(cfg.start_episode) + int(cfg.num_episodes) - 1],
        "episodes": int(best["episodes"]),
        "max_steps": int(cfg.max_steps),
        "images": bool(cfg.images),
        "best_time_s": dt,
        "best_steps": steps,
        "best_steps_per_s": (steps / dt) if dt > 0 else None,
        "best_episodes_per_s": (int(best["episodes"]) / dt) if dt > 0 else None,
        "maxrss_mb": _maxrss_mb(),
        "all_runs": runs,
        "note": (
            "RLDS 为 episode-level 读取；taken_steps 约等于 episodes*max_steps（最后一条可能不足）。"
            " index_mode=positional 时 start_episode/num_episodes 是按数据集内部顺序切片；"
            " index_mode=file_path 时按 episode_metadata.file_path 解析出的 episode id 选择。"
        ),
    }


def _as_f32_np(x):
    try:
        import numpy as np  # type: ignore

        a = _tensor_to_numpy(x)
        a = np.asarray(a)
        if a.dtype == np.float64:
            a = a.astype(np.float32)
        if a.dtype != np.float32:
            a = a.astype(np.float32, copy=False)
        return a
    except Exception:
        return x


def _as_i64_np(x):
    try:
        import numpy as np  # type: ignore

        a = _tensor_to_numpy(x)
        a = np.asarray(a)
        if a.dtype != np.int64:
            a = a.astype(np.int64, copy=False)
        return a
    except Exception:
        return x


def _nan_f32(shape):
    import numpy as np  # type: ignore

    return np.full(shape, np.nan, dtype=np.float32)


def _align_step_batch_raw_to_canonical(raw: dict[str, Any]) -> dict[str, Any]:
    """
    训练端常见 align：把 joint/gripper 拼成 state，并补齐 canonical 字段名。
    输入 raw 必须包含（numpy arrays）：
      - action: [B,7]
      - joint_position: [B,7]
      - gripper_position: [B,1]
      - cartesian_position: [B,6]（可为 NaN）
    """
    import numpy as np  # type: ignore

    action = np.asarray(raw["action"], dtype=np.float32)
    joint = np.asarray(raw["joint_position"], dtype=np.float32)
    grip = np.asarray(raw["gripper_position"], dtype=np.float32)
    cart = np.asarray(raw["cartesian_position"], dtype=np.float32)
    state = np.concatenate([joint, grip], axis=-1).astype(np.float32, copy=False)  # [B,8]
    out = {
        "action": action,
        "observation.joint_position": joint,
        "observation.gripper_position": grip,
        "observation.cartesian_position": cart,
        "observation.state": state,
    }
    # multi-cam images（uint8 HWC），若存在则透传到 canonical 命名
    imgs = raw.get("images")
    if isinstance(imgs, dict):
        for k, v in imgs.items():
            if v is None:
                continue
            arr = np.asarray(v)
            out[f"observation.images.{k}"] = arr
    return out


def _make_lerobot_frame_indices(
    *,
    dataset,
    target_episodes: list[int],
    max_steps: int,
) -> list[int]:
    frames: list[int] = []
    for ep in target_episodes:
        ep = int(ep)
        from_idx = int(_tensor_to_numpy(dataset.episode_data_index["from"][ep]).item())
        to_idx = int(_tensor_to_numpy(dataset.episode_data_index["to"][ep]).item())
        end_idx = min(to_idx, from_idx + int(max_steps))
        if end_idx <= from_idx:
            continue
        frames.extend(list(range(from_idx, end_idx)))
    return frames


def _make_m1_iterator_lerobot(
    *,
    lerobot_data_root: str,
    lerobot_chunk_id: int,
    start_episode: int,
    num_episodes: int,
    max_steps: int,
    batch_size: int,
    num_workers: int,
    prefetch: int,
    shuffle: bool,
    seed: int,
    batch_format: str,
    images: bool,
    decoded_cache_dir: str = "",
    decoded_cache_readonly: bool = False,
    profile_dataloader: bool = False,
):
    try:
        import numpy as np  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError(f"缺少 numpy: {e}") from e
    try:
        import torch  # type: ignore
        from torch.utils.data import DataLoader, Dataset  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError(f"缺少 torch（LeRobot M1/M3 依赖 torch DataLoader）: {e}") from e

    try:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
        except Exception:  # pragma: no cover
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError(f"缺少 lerobot: {e}") from e

    dataset_root = Path(lerobot_data_root)
    info = _load_lerobot_info_json(dataset_root)
    chunk_size = int(info.get("chunks_size", 1000))
    total_episodes = int(info["total_episodes"])
    chunk_episodes = _episode_range_for_chunk(
        chunk_id=int(lerobot_chunk_id),
        chunk_size=chunk_size,
        total_episodes=total_episodes,
    )
    win_start = int(start_episode)
    win_end = int(start_episode) + int(num_episodes)
    target_eps = [e for e in chunk_episodes if win_start <= int(e) < win_end]
    if not target_eps:
        raise RuntimeError(f"LeRobot: target episodes 为空（chunk_id={lerobot_chunk_id}, range={win_start}..{win_end-1}）")

    base = LeRobotDataset(str(dataset_root), episodes=chunk_episodes)
    if not hasattr(base, "episode_data_index"):
        raise RuntimeError("LeRobotDataset 缺少 episode_data_index，无法按 episode 定位 frame 索引范围。")
    if not hasattr(base, "hf_dataset"):
        raise RuntimeError("LeRobotDataset 缺少 hf_dataset，无法在 images=False 时避免视频解码。")

    frame_indices = _make_lerobot_frame_indices(dataset=base, target_episodes=target_eps, max_steps=int(max_steps))
    if not frame_indices:
        raise RuntimeError("LeRobot: frame_indices 为空（可能 max_steps 太小/episode 空）。")

    # 图像 key 映射：LeRobot dataset 样本里使用长 key；benchmark batch['images'] 使用短 key（更接近 RLDS）。
    img_key_map = [
        ("wrist_image_left", "observation.images.wrist_image_left"),
        ("exterior_image_1_left", "observation.images.exterior_image_1_left"),
        ("exterior_image_2_left", "observation.images.exterior_image_2_left"),
    ]
    cache_dir = str(decoded_cache_dir or "").strip()
    cache_on = bool(images) and bool(cache_dir)
    read_mode = "__getitem__(decode_video)" if bool(images) else "hf_dataset(no_video_decode)"
    if cache_on:
        read_mode = "frame_cache(hf_dataset+np.load; miss->decode_video+write_npy)" + ("[RO]" if bool(decoded_cache_readonly) else "")

    _log_lines_once(
        ("lerobot_iter", str(dataset_root), int(lerobot_chunk_id), int(start_episode), int(num_episodes), int(max_steps), bool(images)),
        [
            f"[LEROBOT] data_root={dataset_root}",
            f"[LEROBOT] chunk_id={int(lerobot_chunk_id)} chunk_size={chunk_size} total_episodes={total_episodes} "
            f"chunk_episode_range=[{chunk_episodes[0]},{chunk_episodes[-1]}]",
            f"[LEROBOT] target_episode_range=[{win_start},{win_end-1}] target_eps={len(target_eps)} frames={len(frame_indices)}",
            f"[LEROBOT] images={bool(images)} batch_size={int(batch_size)} num_workers={int(num_workers)} "
            f"prefetch={int(prefetch)} shuffle={bool(shuffle)} batch_format={batch_format}",
            f"[LEROBOT] read_mode={read_mode}",
            (
                f"[LEROBOT] decoded_frame_cache_dir={Path(cache_dir).expanduser().absolute()} readonly={bool(decoded_cache_readonly)}"
                if cache_on
                else "[LEROBOT] decoded_frame_cache_dir=OFF"
            ),
            (
                f"[LEROBOT] image_key_map={[(a, b) for (a, b) in img_key_map]}"
                if bool(images)
                else "[LEROBOT] image_key_map=[]"
            ),
        ],
    )

    class _FrameDataset(Dataset):
        def __init__(self, base_ds, frames: list[int]):
            self.base = base_ds
            self.frames = frames
            self.cache_on = bool(cache_on)
            self.cache_dir = str(cache_dir)
            self.cache_readonly = bool(decoded_cache_readonly)

        def __len__(self) -> int:
            return int(len(self.frames))

        def __getitem__(self, i: int) -> dict[str, Any]:
            t0 = _now_s()
            idx = int(self.frames[int(i)])
            t_fetch0 = _now_s()
            imgs_from_cache: dict[str, Any] | None = None
            if not images:
                s = self.base.hf_dataset[idx]
            else:
                # images=True：若开启 decoded frame cache，命中则完全绕过视频解码（只读 hf_dataset + np.load）
                if self.cache_on:
                    cam_paths = {
                        short: _decoded_frame_cache_path(
                            cache_dir=self.cache_dir,
                            backend="lerobot",
                            dataset_root=dataset_root,
                            cam_key=short,
                            frame_index=idx,
                            ext="npy",
                        )
                        for (short, _full) in img_key_map
                    }
                    try:
                        hit = all(p.exists() for p in cam_paths.values())
                    except Exception:
                        hit = False
                    if hit:
                        import numpy as _np  # type: ignore

                        s = self.base.hf_dataset[idx]
                        # best-effort：cache 文件可能因为中断/并发写入导致损坏；遇到异常则视为 miss，回退到正常解码路径
                        try:
                            loaded: dict[str, Any] = {}
                            for k, p in cam_paths.items():
                                loaded[k] = _np.load(str(p), allow_pickle=False)
                            imgs_from_cache = loaded
                        except Exception:
                            imgs_from_cache = None
                    else:
                        s = self.base[idx]  # 触发视频 open/seek/decode
                else:
                    s = self.base[idx]  # 触发视频 open/seek/decode
            t_fetch1 = _now_s()
            action = _as_f32_np(s["action"]).reshape(-1)
            state = _as_f32_np(s["observation.state"]).reshape(-1)  # [8]
            joint = state[:7]
            grip = state[7:8]
            cart = _nan_f32((6,))
            t_extract1 = _now_s()
            out = {
                "action": action.astype(np.float32, copy=False),
                "joint_position": joint.astype(np.float32, copy=False),
                "gripper_position": grip.astype(np.float32, copy=False),
                "cartesian_position": cart,
            }
            img_convert_s = 0.0
            if images:
                # 触发视频抽帧解码；并统一成 uint8 HWC（与 RLDS 接近）
                imgs: dict[str, Any] = {}
                if isinstance(imgs_from_cache, dict):
                    # cache 命中：直接使用缓存的 uint8 HWC
                    for short, arr in imgs_from_cache.items():
                        imgs[short] = arr
                else:
                    # cache miss / 未开启 cache：走 LeRobot 解码路径
                    for short, full in img_key_map:
                        if full in s:
                            t_img0 = _now_s()
                            arr = _chw_float01_to_uint8_hwc(s[full])
                            imgs[short] = arr
                            img_convert_s += float(_now_s() - t_img0)
                    # 写入 cache（best-effort）
                    if self.cache_on and (not self.cache_readonly) and imgs:
                        for short, arr in imgs.items():
                            try:
                                p = _decoded_frame_cache_path(
                                    cache_dir=self.cache_dir,
                                    backend="lerobot",
                                    dataset_root=dataset_root,
                                    cam_key=short,
                                    frame_index=idx,
                                    ext="npy",
                                )
                                if not p.exists():
                                    _atomic_save_npy(p, arr)
                            except Exception:
                                pass
                out["images"] = imgs
            if bool(profile_dataloader):
                t1 = _now_s()
                out["__profile__"] = {
                    "sample_total_s": float(t1 - t0),
                    # 近似：索引 + 读压缩数据；images=True 时这里也会包含 video open/seek/decode 的主要开销
                    "sample_fetch_s": float(t_fetch1 - t_fetch0),
                    # numpy cast/split 等
                    "sample_extract_s": float(t_extract1 - t_fetch1),
                    # CHW float01 -> uint8 HWC（不含 seek/decode，本质是 transform）
                    "sample_image_convert_s": float(img_convert_s),
                }
            return out

    def collate(samples: list[dict[str, Any]]) -> Any:
        t0 = _now_s()
        profs = []
        if bool(profile_dataloader):
            for s in samples:
                if isinstance(s, dict) and "__profile__" in s:
                    profs.append(s.get("__profile__"))
                    try:
                        del s["__profile__"]
                    except Exception:
                        pass
        if batch_format == "list":
            out = samples
        else:
            # stack
            action = np.stack([np.asarray(s["action"], dtype=np.float32) for s in samples], axis=0)
            joint = np.stack([np.asarray(s["joint_position"], dtype=np.float32) for s in samples], axis=0)
            grip = np.stack([np.asarray(s["gripper_position"], dtype=np.float32) for s in samples], axis=0)
            cart = np.stack([np.asarray(s["cartesian_position"], dtype=np.float32) for s in samples], axis=0)
            out = {"action": action, "joint_position": joint, "gripper_position": grip, "cartesian_position": cart}
            if images:
                imgs0 = samples[0].get("images", {}) if samples else {}
                if isinstance(imgs0, dict):
                    imgs: dict[str, Any] = {}
                    for k in imgs0.keys():
                        imgs[k] = np.stack([np.asarray(s.get("images", {}).get(k), dtype=np.uint8) for s in samples], axis=0)
                    out["images"] = imgs

        t1 = _now_s()
        if bool(profile_dataloader):
            try:
                # 注意：num_workers>0 时，collate_fn 在 worker 子进程中执行；
                # 因此不能把 profile 仅存在函数静态变量里（主进程看不到）。
                # 这里把每个 batch 的 profile 塞进返回 batch 的特殊 key，随 batch 一起回传到主进程。
                if isinstance(out, dict):
                    out["__profile_batch__"] = {
                        "batch_size": int(len(samples)),
                        "collate_s": float(t1 - t0),
                        "sample_total_s_sum": float(sum(float(p.get("sample_total_s", 0.0)) for p in profs if isinstance(p, dict))),
                        "sample_fetch_s_sum": float(sum(float(p.get("sample_fetch_s", 0.0)) for p in profs if isinstance(p, dict))),
                        "sample_extract_s_sum": float(sum(float(p.get("sample_extract_s", 0.0)) for p in profs if isinstance(p, dict))),
                        "sample_image_convert_s_sum": float(
                            sum(float(p.get("sample_image_convert_s", 0.0)) for p in profs if isinstance(p, dict))
                        ),
                    }
            except Exception:
                pass
        return out

    g = torch.Generator()
    g.manual_seed(int(seed))

    dl = DataLoader(
        _FrameDataset(base, frame_indices),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=False,
        drop_last=True,
        persistent_workers=(int(num_workers) > 0),
        generator=g,
        collate_fn=collate,
        **({"prefetch_factor": int(prefetch)} if int(num_workers) > 0 else {}),
    )

    class _Iter:
        def __init__(self, loader):
            self.loader = loader
            self.it = iter(loader)
            self._measured_start = 0
            self._batch_profiles: list[dict[str, Any]] = []

        def __iter__(self):
            return self

        def __next__(self):
            try:
                b = next(self.it)
            except StopIteration:
                self.it = iter(self.loader)
                b = next(self.it)

            if bool(profile_dataloader) and isinstance(b, dict) and "__profile_batch__" in b:
                try:
                    p = b.pop("__profile_batch__")
                    if isinstance(p, dict):
                        self._batch_profiles.append(p)
                except Exception:
                    pass
            return b

        def profile_mark_measured_start(self) -> None:
            if not bool(profile_dataloader):
                return
            self._measured_start = int(len(self._batch_profiles))

        def profile_report_measured(self) -> dict[str, Any] | None:
            if not bool(profile_dataloader):
                return None
            profs = list(self._batch_profiles[self._measured_start :])
            if not profs:
                return None

            def xs(key: str) -> list[float]:
                return [float(p.get(key, 0.0)) for p in profs if isinstance(p, dict)]

            return {
                "backend": "lerobot",
                "note": (
                    "LeRobot 分段计时：sample_fetch_s_sum≈Sample+Read(+video open/seek/decode 的主要部分，images=True 时)；"
                    "sample_extract_s_sum≈Transform(数值字段转换/拆分)；"
                    "sample_image_convert_s_sum≈Transform(把 LeRobot CHW float01 转成 uint8 HWC)；"
                    "collate_s≈Collate(组 batch)。"
                ),
                "batches": int(len(profs)),
                "collate_s": _summarize_times_s(xs("collate_s")),
                "sample_total_s_sum": _summarize_times_s(xs("sample_total_s_sum")),
                "sample_fetch_s_sum": _summarize_times_s(xs("sample_fetch_s_sum")),
                "sample_extract_s_sum": _summarize_times_s(xs("sample_extract_s_sum")),
                "sample_image_convert_s_sum": _summarize_times_s(xs("sample_image_convert_s_sum")),
            }

    return _Iter(dl)


def _make_m1_iterator_rlds(
    *,
    rlds_dataset_dir: str,
    start_episode: int,
    num_episodes: int,
    max_steps: int,
    batch_size: int,
    num_workers: int,
    prefetch: int,
    shuffle: bool,
    seed: int,
    batch_format: str,
    images: bool,
    profile_dataloader: bool = False,
):
    try:
        import tensorflow as tf  # type: ignore
        import tensorflow_datasets as tfds  # type: ignore
    except ModuleNotFoundError as e:
        raise RuntimeError(f"缺少 tensorflow/tensorflow_datasets: {e}") from e

    # episode dataset
    builder = tfds.builder_from_directory(str(rlds_dataset_dir))

    def _collect_tfds_image_feature_paths() -> list[str]:
        """
        对齐 `Rldsdtaloader.py` 的做法：从 builder.info.features 里自动枚举所有 tfds.features.Image 的路径，
        以便在 images=False 时对所有图像字段做 SkipDecoding（避免硬编码 observation key）。
        返回的 path 形如：steps/observation/wrist_image_left
        """
        image_paths: list[str] = []

        def _collect(feat, prefix: str) -> None:
            # FeaturesDict / dict
            if hasattr(tfds.features, "FeaturesDict") and isinstance(feat, tfds.features.FeaturesDict):
                for k, v in feat.items():
                    p = f"{prefix}/{k}" if prefix else str(k)
                    _collect(v, p)
                return
            if isinstance(feat, dict):
                for k, v in feat.items():
                    p = f"{prefix}/{k}" if prefix else str(k)
                    _collect(v, p)
                return

            # Sequence（RLDS 的 steps 通常是 Sequence）
            if hasattr(tfds.features, "Sequence") and isinstance(feat, tfds.features.Sequence):
                _collect(feat.feature, prefix)
                return

            # Image
            if hasattr(tfds.features, "Image") and isinstance(feat, tfds.features.Image):
                if prefix:
                    image_paths.append(prefix)
                return

        _collect(builder.info.features, "")
        return image_paths

    def _collect_observation_image_relpaths() -> list[str]:
        """
        返回 steps/observation 下所有 Image feature 的相对路径（去掉 'steps/observation/' 前缀）。
        例如：
          - 'wrist_image_left'
          - 'camera/front'（若 observation 内有嵌套结构）
        """
        prefix = "steps/observation/"
        rels: list[str] = []
        for p in _collect_tfds_image_feature_paths():
            if isinstance(p, str) and p.startswith(prefix):
                rels.append(p[len(prefix) :])
        return rels

    obs_img_relpaths = _collect_observation_image_relpaths() if bool(images) else []
    # 输出到 batch['images'] 时使用的 key：把嵌套路径用 '.' 展平，避免 '/' 影响下游展示/统计
    obs_img_out_keys = [p.replace("/", ".") for p in obs_img_relpaths]
    obs_img_out_keys_set = set(obs_img_out_keys)

    decoders = None
    if not bool(images):
        # 不读图像时，源头 SkipDecoding：避免多相机图像解码带来巨大 CPU/RAM 开销
        try:
            image_paths = _collect_tfds_image_feature_paths()
            if image_paths:
                decoders = {p: tfds.decode.SkipDecoding() for p in image_paths}
        except Exception:
            decoders = None

    try:
        ds = builder.as_dataset(split="train", decoders=decoders)
    except Exception:
        ds = builder.as_dataset(split="train")

    stats_agg = None
    tfdata_stats_supported = False
    if bool(profile_dataloader):
        # TF 版本/构建差异很大：有些环境（例如你这里的 TF 2.13.0 build）并不包含 StatsAggregator。
        try:
            tfdata_stats_supported = bool(hasattr(getattr(tf, "data", None), "experimental")) and bool(
                hasattr(tf.data.experimental, "StatsAggregator")
            )
        except Exception:
            tfdata_stats_supported = False
        if tfdata_stats_supported:
            try:
                stats_agg = tf.data.experimental.StatsAggregator()
                opt = tf.data.Options()
                if hasattr(opt, "experimental_stats"):
                    opt.experimental_stats.aggregator = stats_agg
                    opt.experimental_stats.latency_all_edges = True
                ds = ds.with_options(opt)
            except Exception:
                stats_agg = None

    # 打印一份“类似 Rldsdtaloader.py 的”可读日志，便于对齐/排查
    try:
        all_img_paths = _collect_tfds_image_feature_paths()
        _log_lines_once(
            ("rlds_iter", str(rlds_dataset_dir), int(start_episode), int(num_episodes), int(max_steps), bool(images)),
            [
                f"[RLDS] dataset_dir={rlds_dataset_dir}",
                f"[RLDS] builder={getattr(builder, 'name', 'unknown')} version={str(getattr(builder, 'version', 'unknown'))}",
                f"[RLDS] images={bool(images)} batch_size={int(batch_size)} num_workers={int(num_workers)} "
                f"prefetch={int(prefetch)} shuffle={bool(shuffle)} batch_format={batch_format}",
                f"[RLDS] tfds_image_feature_paths(count={len(all_img_paths)}): {all_img_paths[:50]}{' ...' if len(all_img_paths) > 50 else ''}",
                (
                    f"[RLDS] skip_decoding_images=ON (count={len(all_img_paths)})"
                    if (not bool(images) and all_img_paths)
                    else "[RLDS] skip_decoding_images=OFF"
                ),
                (
                    f"[RLDS] observation_image_keys(count={len(obs_img_out_keys)}): {obs_img_out_keys[:50]}{' ...' if len(obs_img_out_keys) > 50 else ''}"
                    if bool(images)
                    else "[RLDS] observation_image_keys(count=0)"
                ),
            ],
        )
    except Exception:
        pass

    if int(start_episode) > 0:
        ds = ds.skip(int(start_episode))
    ds = ds.take(int(num_episodes))
    # flatten steps
    ds = ds.flat_map(lambda ep: ep["steps"].take(int(max_steps)))

    def _get_obs_path(obs, relpath: str):
        x = obs
        for part in str(relpath).split("/"):
            if not part:
                continue
            x = x[part]
        return x

    def pick(step):
        obs = step["observation"]
        # Droid RLDS 常见字段：joint/gripper/cart/action；这里强依赖 key 存在（缺失就早失败，避免默默跑偏）
        joint = obs["joint_position"]
        grip = obs["gripper_position"]
        cart = obs["cartesian_position"]
        action = step["action"]
        out = {
            "action": tf.cast(action, tf.float32),
            "joint_position": tf.cast(joint, tf.float32),
            "gripper_position": tf.cast(grip, tf.float32),
            "cartesian_position": tf.cast(cart, tf.float32),
        }
        if images:
            # 不硬编码相机名：按 TFDS features 中声明的 Image paths 枚举
            for rel, out_k in zip(obs_img_relpaths, obs_img_out_keys):
                out[out_k] = _get_obs_path(obs, rel)
        return out

    npc = int(num_workers) if int(num_workers) > 0 else 1
    ds = ds.map(pick, num_parallel_calls=npc, deterministic=not bool(shuffle))
    if bool(shuffle):
        # 注意：这里 shuffle 是 step-level，不等价 episode-level；用于“结构组织/索引/shuffle”对比时请单独解读
        ds = ds.shuffle(buffer_size=max(1024, int(batch_size) * 8), seed=int(seed), reshuffle_each_iteration=True)

    ds = ds.batch(int(batch_size), drop_remainder=True)
    ds = ds.prefetch(int(prefetch))
    ds = ds.repeat()

    it = iter(ds)

    class _Iter:
        def __init__(self):
            self._measured_start = 0
            self._getnext_s: list[float] = []
            self._to_numpy_s: list[float] = []

        def __iter__(self):
            return self

        def __next__(self):
            t0 = _now_s()
            b = next(it)
            t1 = _now_s()
            out = self._to_out(b)
            t2 = _now_s()
            if bool(profile_dataloader):
                self._getnext_s.append(float(t1 - t0))
                self._to_numpy_s.append(float(t2 - t1))
            return out

        def _to_out(self, b):
            if batch_format == "list":
                out_list = [
                    {
                        "action": b["action"][i].numpy(),
                        "joint_position": b["joint_position"][i].numpy(),
                        "gripper_position": b["gripper_position"][i].numpy(),
                        "cartesian_position": b["cartesian_position"][i].numpy(),
                    }
                    for i in range(int(batch_size))
                ]
                if images:
                    for i in range(int(batch_size)):
                        imgs = {}
                        for k in obs_img_out_keys:
                            imgs[k] = b[k][i].numpy()
                        out_list[i]["images"] = imgs
                return out_list

            out = {k: v.numpy() for k, v in b.items() if k not in obs_img_out_keys_set}
            if images:
                out["images"] = {k: b[k].numpy() for k in obs_img_out_keys}
            return out

        def profile_mark_measured_start(self) -> None:
            if not bool(profile_dataloader):
                return
            self._measured_start = int(len(self._getnext_s))

        def profile_report_measured(self) -> dict[str, Any] | None:
            if not bool(profile_dataloader):
                return None
            gxs = self._getnext_s[self._measured_start :]
            nxs = self._to_numpy_s[self._measured_start :]
            tf_stats: str | None
            if not tfdata_stats_supported:
                tf_stats = "unavailable: this TensorFlow build does not provide tf.data.experimental.StatsAggregator"
            elif stats_agg is None:
                tf_stats = "unavailable: failed to attach StatsAggregator"
            else:
                try:
                    tf_stats = str(stats_agg.get_summary())
                except Exception:
                    tf_stats = "unavailable: StatsAggregator.get_summary() failed"
            return {
                "backend": "rlds",
                "note": (
                    "RLDS 分段计时为 best-effort：getnext_s 包含（flatten/parsing + Sample+Read + Decode + tf.data 内部 batch/prefetch）；"
                    "to_numpy_s 是把 Tensor 转成 numpy 并组装 images dict 的 Python 开销。"
                ),
                "getnext_s": _summarize_times_s([float(x) for x in gxs]),
                "to_numpy_s": _summarize_times_s([float(x) for x in nxs]),
                "tfdata_stats_summary": tf_stats,
            }

    return _Iter()


def run_m1_loader_only(cfg: dict[str, Any]) -> dict[str, Any]:
    backend = str(cfg["backend"])
    profile_dataloader = bool(cfg.get("profile_dataloader", False))
    effective_repeats = int(cfg.get("repeats", 1))
    allow_rlds_repeats = bool(cfg.get("rlds_allow_repeats", False))
    note = None
    if backend == "rlds" and effective_repeats > 1:
        # TFDS/tf.data 反复创建 iterator 容易导致内存不释放（实际观测会 OOM kill）
        if not bool(allow_rlds_repeats):
            note = f"backend=rlds: repeats 从 {effective_repeats} 强制降为 1（避免 tf.data iterator 内存累积导致 OOM；如需开启请加 --rlds-allow-repeats）"
            effective_repeats = 1
        else:
            note = f"backend=rlds: repeats={effective_repeats}（已开启 --rlds-allow-repeats；将复用同一个 iterator across repeats）"
    results_by_workers: list[dict[str, Any]] = []
    for w in cfg["workers_list"]:
        w = int(w)
        try:
            _log(f"[M1] backend={backend} workers={w} starting ...")
            if backend == "lerobot":
                def make_it():
                    return _make_m1_iterator_lerobot(
                        lerobot_data_root=str(cfg["lerobot_data_root"]),
                        lerobot_chunk_id=int(cfg["lerobot_chunk_id"]),
                        start_episode=int(cfg["start_episode"]),
                        num_episodes=int(cfg["num_episodes"]),
                        max_steps=int(cfg["max_steps"]),
                        batch_size=int(cfg["batch_size"]),
                        num_workers=w,
                        prefetch=int(cfg["prefetch"]),
                        shuffle=bool(cfg["shuffle"]),
                        seed=int(cfg["seed"]),
                        batch_format=str(cfg["batch_format"]),
                        images=bool(cfg.get("images", False)),
                        decoded_cache_dir=str(cfg.get("decoded_cache_dir", "")),
                        decoded_cache_readonly=bool(cfg.get("decoded_cache_readonly", False)),
                        profile_dataloader=profile_dataloader,
                    )
            elif backend == "rlds":
                def make_it():
                    return _make_m1_iterator_rlds(
                        rlds_dataset_dir=str(cfg["rlds_dataset_dir"]),
                        start_episode=int(cfg["start_episode"]),
                        num_episodes=int(cfg["num_episodes"]),
                        max_steps=int(cfg["max_steps"]),
                        batch_size=int(cfg["batch_size"]),
                        num_workers=w,
                        prefetch=int(cfg["prefetch"]),
                        shuffle=bool(cfg["shuffle"]),
                        seed=int(cfg["seed"]),
                        batch_format=str(cfg["batch_format"]),
                        images=bool(cfg.get("images", False)),
                        profile_dataloader=profile_dataloader,
                    )
            else:
                return {"ok": False, "error": f"unknown backend: {backend}"}

            def batch_meta_fn(batch):
                # 估算每 step 的“解码后图像字节数”（多相机）
                imgs = batch.get("images") if isinstance(batch, dict) else None
                if not isinstance(imgs, dict):
                    return {"bytes_per_step_images": 0, "num_cams": 0}
                total = 0
                cams = 0
                for _k, v in imgs.items():
                    if v is None:
                        continue
                    try:
                        total += int(getattr(v, "nbytes"))
                        cams += 1
                    except Exception:
                        pass
                bsz = int(batch.get("action").shape[0]) if isinstance(batch, dict) and "action" in batch else None
                bps = int(total // bsz) if bsz and bsz > 0 else None
                return {"bytes_per_step_images": bps, "num_cams": cams}

            bench = _run_iter_benchmark(
                make_iterator=make_it,
                iters=int(cfg["iters"]),
                warmup=int(cfg["warmup"]),
                repeats=int(effective_repeats),
                batch_meta_fn=batch_meta_fn,
                reuse_iterator_across_repeats=(backend == "rlds" and bool(allow_rlds_repeats) and int(effective_repeats) > 1),
            )

            # 吞吐：batches/s 与 steps/s（按 batch_size 粗略估算）
            mean_iter = float(bench["best"]["iter_time_s"]["mean_s"] or 0.0) if bench.get("best") else 0.0
            bps = (1.0 / mean_iter) if mean_iter > 0 else None
            sps = (float(cfg["batch_size"]) / mean_iter) if mean_iter > 0 else None

            results_by_workers.append(
                {
                    "workers": w,
                    "ok": True,
                    "throughput": {"batches_per_s": bps, "steps_per_s": sps},
                    **bench,
                }
            )
            _log(f"[M1] backend={backend} workers={w} done")
            if backend == "rlds":
                # 尽量释放 TF 的后台资源，避免不同 workers 点累积
                try:
                    import gc

                    gc.collect()
                except Exception:
                    pass
                try:
                    import tensorflow as tf  # type: ignore

                    tf.keras.backend.clear_session()
                except Exception:
                    pass
        except Exception as e:
            results_by_workers.append({"workers": w, "ok": False, "error": str(e)})
            _log(f"[M1] backend={backend} workers={w} FAILED: {e}")

    out = {"ok": True, "mode": "m1", "backend": backend, "by_workers": results_by_workers}
    if note:
        out["note"] = note
    return out


def _dump_raw_episode_dir(
    *,
    out_dir: Path,
    episode_index: int,
    action,
    joint_position,
    gripper_position,
    cartesian_position,
    timestamp,
    language_instruction: list[str],
    meta_extra: dict[str, Any],
) -> Path:
    import numpy as np  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    action = np.asarray(action, dtype=np.float32)
    joint_position = np.asarray(joint_position, dtype=np.float32)
    gripper_position = np.asarray(gripper_position, dtype=np.float32)
    cartesian_position = np.asarray(cartesian_position, dtype=np.float32)
    timestamp = np.asarray(timestamp, dtype=np.float32).reshape(-1)
    T = int(action.shape[0])
    ep_vec = np.full((T,), int(episode_index), dtype=np.int64)

    np.savez_compressed(
        out_dir / "tensors.npz",
        action=action,
        joint_position=joint_position,
        gripper_position=gripper_position,
        cartesian_position=cartesian_position,
        timestamp=timestamp,
        episode_index=ep_vec,
    )
    (out_dir / "language_instruction.json").write_text(
        json.dumps([str(s) for s in language_instruction], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    meta = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_version": "raw_v1",
        "episode_index": int(episode_index),
        "steps": int(T),
        "keys": ["action", "joint_position", "gripper_position", "cartesian_position", "timestamp", "episode_index"],
        **meta_extra,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_dir


def dump_raw_cache(cfg: dict[str, Any]) -> dict[str, Any]:
    """
    M2：把 RLDS/LeRobot 都 dump 成同一种 raw_v1（不含图像）。
    输出：
      raw_cache_dir/raw_v1/episode_XXXXXX/{meta.json,tensors.npz,language_instruction.json}
    """
    if bool(cfg.get("images", False)):
        return {"ok": False, "error": "M2（raw dump）当前实现不支持图像；请用 --no-images。"}

    backend = str(cfg["backend"])
    raw_root = Path(str(cfg["raw_cache_dir"])) / "raw_v1" / backend
    raw_root.mkdir(parents=True, exist_ok=True)

    dumped: list[str] = []
    t0, cpu0, _, io0 = _resource_snapshot_start()
    try:
        if backend == "rlds":
            try:
                import tensorflow_datasets as tfds  # type: ignore
            except ModuleNotFoundError as e:
                return {"ok": False, "error": f"缺少 tensorflow_datasets: {e}"}
            builder = tfds.builder_from_directory(str(cfg["rlds_dataset_dir"]))
            ds = builder.as_dataset(split="train")
            if int(cfg["start_episode"]) > 0:
                ds = ds.skip(int(cfg["start_episode"]))
            for i, ep in enumerate(ds.take(int(cfg["num_episodes"]))):
                ep_idx = int(cfg["start_episode"]) + int(i)
                steps = ep["steps"].take(int(cfg["max_steps"]))
                actions = []
                joint = []
                grip = []
                cart = []
                ts = []
                lang = []
                for j, step in enumerate(steps):
                    actions.append(step["action"].numpy().astype("float32", copy=False))
                    obs = step["observation"]
                    joint.append(obs["joint_position"].numpy().astype("float32", copy=False))
                    grip.append(obs["gripper_position"].numpy().astype("float32", copy=False))
                    cart.append(obs["cartesian_position"].numpy().astype("float32", copy=False))
                    ts.append(float(j))
                    li = step.get("language_instruction", None)
                    try:
                        v = li.numpy() if li is not None else b""
                        if isinstance(v, (bytes, bytearray)):
                            lang.append(v.decode("utf-8", errors="replace"))
                        else:
                            lang.append(str(v))
                    except Exception:
                        lang.append("")
                import numpy as np  # type: ignore

                action_a = np.stack(actions, axis=0) if actions else np.zeros((0, 7), dtype=np.float32)
                joint_a = np.stack(joint, axis=0) if joint else np.zeros((0, 7), dtype=np.float32)
                grip_a = np.stack(grip, axis=0) if grip else np.zeros((0, 1), dtype=np.float32)
                cart_a = np.stack(cart, axis=0) if cart else np.zeros((0, 6), dtype=np.float32)
                ts_a = np.asarray(ts, dtype=np.float32)
                out_dir = raw_root / f"episode_{ep_idx:06d}"
                _dump_raw_episode_dir(
                    out_dir=out_dir,
                    episode_index=ep_idx,
                    action=action_a,
                    joint_position=joint_a,
                    gripper_position=grip_a,
                    cartesian_position=cart_a,
                    timestamp=ts_a,
                    language_instruction=lang if len(lang) == int(action_a.shape[0]) else (lang + [""] * int(action_a.shape[0]))[: int(action_a.shape[0])],
                    meta_extra={"source": "rlds", "rlds_dataset_dir": str(cfg["rlds_dataset_dir"])},
                )
                dumped.append(str(out_dir))
                _log(f"[EXPORT] raw_episode_dir={out_dir}")
        elif backend == "lerobot":
            try:
                import numpy as np  # type: ignore
            except ModuleNotFoundError as e:
                return {"ok": False, "error": f"缺少 numpy: {e}"}
            try:
                try:
                    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
                except Exception:  # pragma: no cover
                    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
            except ModuleNotFoundError as e:
                return {"ok": False, "error": f"缺少 lerobot: {e}"}

            dataset_root = Path(str(cfg["lerobot_data_root"]))
            info = _load_lerobot_info_json(dataset_root)
            chunk_size = int(info.get("chunks_size", 1000))
            total_episodes = int(info["total_episodes"])
            chunk_episodes = _episode_range_for_chunk(
                chunk_id=int(cfg["lerobot_chunk_id"]),
                chunk_size=chunk_size,
                total_episodes=total_episodes,
            )
            win_start = int(cfg["start_episode"])
            win_end = int(cfg["start_episode"]) + int(cfg["num_episodes"])
            target_eps = [e for e in chunk_episodes if win_start <= int(e) < win_end]
            if not target_eps:
                return {"ok": False, "error": f"LeRobot: target episodes 为空（chunk_id={cfg['lerobot_chunk_id']}, range={win_start}..{win_end-1}）"}

            base = LeRobotDataset(str(dataset_root), episodes=chunk_episodes)
            if not hasattr(base, "episode_data_index") or not hasattr(base, "hf_dataset"):
                return {"ok": False, "error": "LeRobotDataset 缺少 episode_data_index/hf_dataset，无法在不解码视频的情况下按 episode dump raw。"}

            tasks = None
            try:
                if hasattr(base, "meta") and hasattr(base.meta, "tasks"):
                    tasks = list(getattr(base.meta, "tasks"))
            except Exception:
                tasks = None

            for ep in target_eps:
                ep = int(ep)
                from_idx = int(_tensor_to_numpy(base.episode_data_index["from"][ep]).item())
                to_idx = int(_tensor_to_numpy(base.episode_data_index["to"][ep]).item())
                end_idx = min(to_idx, from_idx + int(cfg["max_steps"]))
                if end_idx <= from_idx:
                    continue

                actions = []
                joint = []
                grip = []
                cart = []
                ts = []
                lang = []
                task_str = ""
                for idx in range(from_idx, end_idx):
                    s = base.hf_dataset[idx]
                    a = np.asarray(_tensor_to_numpy(s["action"]), dtype=np.float32).reshape(-1)
                    st = np.asarray(_tensor_to_numpy(s["observation.state"]), dtype=np.float32).reshape(-1)
                    actions.append(a)
                    joint.append(st[:7])
                    grip.append(st[7:8])
                    cart.append(np.full((6,), np.nan, dtype=np.float32))
                    # timestamp 字段不保证存在，保底用 frame_index
                    if "timestamp" in s:
                        ts.append(float(np.asarray(_tensor_to_numpy(s["timestamp"])).reshape(-1)[0]))
                    elif "frame_index" in s:
                        ts.append(float(np.asarray(_tensor_to_numpy(s["frame_index"])).reshape(-1)[0]))
                    else:
                        ts.append(float(len(ts)))
                    if not task_str:
                        try:
                            ti = int(np.asarray(_tensor_to_numpy(s.get("task_index", 0))).reshape(-1)[0])
                            if tasks is not None and 0 <= ti < len(tasks):
                                task_str = str(tasks[ti])
                        except Exception:
                            task_str = ""
                task_str = task_str or ""
                lang = [task_str] * int(len(actions))

                action_a = np.stack(actions, axis=0)
                joint_a = np.stack(joint, axis=0)
                grip_a = np.stack(grip, axis=0)
                cart_a = np.stack(cart, axis=0)
                ts_a = np.asarray(ts, dtype=np.float32)

                out_dir = raw_root / f"episode_{ep:06d}"
                _dump_raw_episode_dir(
                    out_dir=out_dir,
                    episode_index=ep,
                    action=action_a,
                    joint_position=joint_a,
                    gripper_position=grip_a,
                    cartesian_position=cart_a,
                    timestamp=ts_a,
                    language_instruction=lang,
                    meta_extra={"source": "lerobot", "lerobot_data_root": str(cfg["lerobot_data_root"]), "lerobot_chunk_id": int(cfg["lerobot_chunk_id"])},
                )
                dumped.append(str(out_dir))
                _log(f"[EXPORT] raw_episode_dir={out_dir}")
        else:
            return {"ok": False, "error": f"unknown backend: {backend}"}
    finally:
        res = _resource_snapshot_end(t0, cpu0, io0)

    return {
        "ok": True,
        "raw_root": str(raw_root),
        "dumped_episodes": dumped,
        "resources": _summarize_resources(res),
    }


def _align_raw_episode_to_canonical(
    *,
    episode_index: int,
    raw_tensors: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np  # type: ignore

    action = np.asarray(raw_tensors["action"], dtype=np.float32)
    joint = np.asarray(raw_tensors["joint_position"], dtype=np.float32)
    grip = np.asarray(raw_tensors["gripper_position"], dtype=np.float32)
    cart = np.asarray(raw_tensors["cartesian_position"], dtype=np.float32)
    ts = np.asarray(raw_tensors.get("timestamp", np.arange(action.shape[0], dtype=np.float32)), dtype=np.float32).reshape(-1)
    T = int(action.shape[0])
    state = np.concatenate([joint, grip], axis=-1).astype(np.float32, copy=False)
    out = {
        "action": action,
        "observation.joint_position": joint,
        "observation.gripper_position": grip,
        "observation.cartesian_position": cart,
        "observation.state": state,
        "reward": np.zeros((T,), dtype=np.float32),
        "discount": np.ones((T,), dtype=np.float32),
        "is_first": np.asarray([True] + [False] * max(0, T - 1), dtype=bool) if T > 0 else np.zeros((0,), dtype=bool),
        "is_last": np.asarray([False] * max(0, T - 1) + ([True] if T > 0 else []), dtype=bool) if T > 0 else np.zeros((0,), dtype=bool),
        "is_terminal": np.zeros((T,), dtype=bool),
        "timestamp": ts.astype(np.float32, copy=False),
        "frame_index": np.arange(T, dtype=np.int64),
        "index": np.arange(T, dtype=np.int64),
        "episode_index": np.full((T,), int(episode_index), dtype=np.int64),
        "task_index": np.zeros((T,), dtype=np.int64),
    }
    return out


def run_m2_align_only(cfg: dict[str, Any]) -> dict[str, Any]:
    if bool(cfg.get("images", False)):
        return {"ok": False, "error": "M2（Align-only）当前实现不支持图像；请用 --no-images。"}

    backend = str(cfg["backend"])
    raw_root = Path(str(cfg["raw_cache_dir"])) / "raw_v1" / backend
    if not raw_root.exists():
        return {"ok": False, "error": f"raw cache 不存在：{raw_root}（先用 --bench m2 --m2-phase dump 生成）"}

    # 如果上游（m2-phase both）给了本次 dump 的 episode 列表，则只 align 这批，避免把历史 raw 混进来
    ep_dirs_from_cfg = cfg.get("m2_episode_dirs")
    if isinstance(ep_dirs_from_cfg, list) and ep_dirs_from_cfg:
        episode_dirs = [Path(str(p)) for p in ep_dirs_from_cfg]
        episode_dirs = [p for p in episode_dirs if (p / "tensors.npz").exists()]
        episode_dirs = sorted(episode_dirs)
    else:
        episode_dirs = sorted([p for p in raw_root.glob("episode_*") if (p / "tensors.npz").exists()])
    if not episode_dirs:
        return {"ok": False, "error": f"raw cache 里找不到 episode_*：{raw_root}"}

    # scaling：把 workers_list 解释为 align 并发度（process 数）
    by_workers: list[dict[str, Any]] = []
    for w in cfg["workers_list"]:
        w = int(w)
        t0, cpu0, _, io0 = _resource_snapshot_start()
        times: list[float] = []
        steps: int = 0

        def align_one(ep_dir: Path) -> tuple[float, int]:
            import numpy as np  # type: ignore

            t = _now_s()
            tensors = dict(np.load(ep_dir / "tensors.npz", allow_pickle=False))
            # align
            ep_idx = int(json.loads((ep_dir / "meta.json").read_text(encoding="utf-8")).get("episode_index", 0))
            canonical = _align_raw_episode_to_canonical(episode_index=ep_idx, raw_tensors=tensors)
            # 可选落盘
            out_dir_s = str(cfg.get("aligned_out_dir") or "").strip()
            if out_dir_s:
                out_dir = Path(out_dir_s) / f"episode_{ep_idx:06d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out_dir / "tensors.npz", **canonical)
                # language/task：直接透传 raw 的 language_instruction
                if (ep_dir / "language_instruction.json").exists():
                    (out_dir / "language_instruction.json").write_text(
                        (ep_dir / "language_instruction.json").read_text(encoding="utf-8"), encoding="utf-8"
                    )
                (out_dir / "task.json").write_text(
                    json.dumps({"task": ""}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                (out_dir / "meta.json").write_text(
                    json.dumps(
                        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source_raw_dir": str(ep_dir), "episode_index": ep_idx},
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                _log(f"[ALIGN] episode_{ep_idx:06d} -> {out_dir}")
            dt = _now_s() - t
            T = int(next(iter(canonical.values())).shape[0]) if canonical else 0
            return float(dt), int(T)

        try:
            if w <= 0:
                for ep_dir in episode_dirs:
                    dt, T = align_one(ep_dir)
                    times.append(dt)
                    steps += int(T)
            else:
                import concurrent.futures

                # 这里用线程池而不是进程池：避免 pickle 本地函数/闭包失败，同时更贴近 “align pipeline” 的 I/O + numpy 计算混合负载。
                with concurrent.futures.ThreadPoolExecutor(max_workers=w) as ex:
                    for dt, T in ex.map(align_one, episode_dirs):
                        times.append(float(dt))
                        steps += int(T)
            res = _resource_snapshot_end(t0, cpu0, io0)
            summ = _summarize_times_s(times)
            total_s = float(sum(times)) if times else 0.0
            by_workers.append(
                {
                    "workers": w,
                    "ok": True,
                    "episodes": int(len(episode_dirs)),
                    "steps": int(steps),
                    "time_s_total": total_s,
                    "episode_time_s": summ,
                    "throughput": {
                        "episodes_per_s": (len(episode_dirs) / total_s) if total_s > 0 else None,
                        "steps_per_s": (steps / total_s) if total_s > 0 else None,
                    },
                    "resources": _summarize_resources(res),
                }
            )
        except Exception as e:
            by_workers.append({"workers": w, "ok": False, "error": str(e)})

    return {"ok": True, "mode": "m2", "raw_root": str(raw_root), "by_workers": by_workers}


def _run_m3_benchmark(
    *,
    make_iterator,
    iters: int,
    warmup: int,
    repeats: int,
    do_align,
    do_work,
    device: str,
    batch_meta_fn=None,
    reuse_iterator_across_repeats: bool = False,
) -> dict[str, Any]:
    reps: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    it = None
    if bool(reuse_iterator_across_repeats):
        it = make_iterator()

    for rep in range(max(1, int(repeats))):
        if it is None:
            it = make_iterator()

        # first batch latency
        # - 若复用 iterator，则只在 rep=0 统计 first_batch（否则已经不再是“冷启动 first batch”语义）
        first_s = None
        res_first = None
        first_meta = None
        if (not bool(reuse_iterator_across_repeats)) or int(rep) == 0:
            t_first0, cpu0, _, io0 = _resource_snapshot_start()
            t0 = _now_s()
            first_batch = next(it)
            first_s = float(_now_s() - t0)
            res_first = _resource_snapshot_end(t_first0, cpu0, io0)
            if batch_meta_fn is not None:
                try:
                    first_meta = batch_meta_fn(first_batch)
                except Exception:
                    first_meta = None
        else:
            _ = next(it)

        # warmup
        for _i in range(max(0, int(warmup))):
            b = next(it)
            _ = do_align(b)
            do_work()

        # measured
        if hasattr(it, "profile_mark_measured_start"):
            try:
                it.profile_mark_measured_start()  # type: ignore[attr-defined]
            except Exception:
                pass
        data_s: list[float] = []
        align_s: list[float] = []
        work_s: list[float] = []
        total_s: list[float] = []
        t_run0, cpu_run0, _, io_run0 = _resource_snapshot_start()
        for _i in range(max(0, int(iters))):
            t_iter0 = _now_s()
            t_data0 = _now_s()
            b = next(it)
            t_data1 = _now_s()
            _ = do_align(b)
            t_align1 = _now_s()
            wt = float(do_work())
            t_iter1 = _now_s()
            data_s.append(float(t_data1 - t_data0))
            align_s.append(float(t_align1 - t_data1))
            work_s.append(float(wt))
            total_s.append(float(t_iter1 - t_iter0))
        res_run = _resource_snapshot_end(t_run0, cpu_run0, io_run0)

        profile = None
        if hasattr(it, "profile_report_measured"):
            try:
                profile = it.profile_report_measured()  # type: ignore[attr-defined]
            except Exception:
                profile = None

        rep_out = {
            "rep": int(rep),
            "first_batch_s": float(first_s) if first_s is not None else None,
            "first_batch_resources": _summarize_resources(res_first) if res_first is not None else None,
            "first_batch_meta": first_meta,
            "data_time_s": _summarize_times_s(data_s),
            "align_time_s": _summarize_times_s(align_s),
            "work_time_s": _summarize_times_s(work_s),
            "total_time_s": _summarize_times_s(total_s),
            "run_resources": _summarize_resources(res_run),
            "profile": profile,
        }
        if bool(reuse_iterator_across_repeats):
            rep_out["note"] = "reused_iterator_across_repeats"
        if device == "cuda":
            idle = [float(d + a) for d, a in zip(data_s, align_s)]
            rep_out["gpu_idle_time_s"] = _summarize_times_s(idle)
        reps.append(rep_out)
        if best is None:
            best = rep_out
        else:
            b0 = float(best["total_time_s"]["mean_s"] or 1e30)
            b1 = float(rep_out["total_time_s"]["mean_s"] or 1e30)
            if b1 < b0:
                best = rep_out
        if not bool(reuse_iterator_across_repeats):
            it = None
    return {"repeats": reps, "best": best}


def run_m3_end_to_end(cfg: dict[str, Any]) -> dict[str, Any]:
    backend = str(cfg["backend"])
    profile_dataloader = bool(cfg.get("profile_dataloader", False))
    effective_repeats = int(cfg.get("repeats", 1))
    allow_rlds_repeats = bool(cfg.get("rlds_allow_repeats", False))
    note = None
    if backend == "rlds" and effective_repeats > 1:
        if not bool(allow_rlds_repeats):
            note = f"backend=rlds: repeats 从 {effective_repeats} 强制降为 1（避免 tf.data iterator 内存累积导致 OOM；如需开启请加 --rlds-allow-repeats）"
            effective_repeats = 1
        else:
            note = f"backend=rlds: repeats={effective_repeats}（已开启 --rlds-allow-repeats；将复用同一个 iterator across repeats）"
    # fake work
    device_req = str(cfg.get("device", "auto"))
    fake_work = str(cfg.get("fake_work", "matmul"))

    try:
        import torch  # type: ignore
    except ModuleNotFoundError:
        torch = None  # type: ignore

    device = "cpu"
    if device_req == "cuda":
        device = "cuda"
    elif device_req == "auto":
        if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():  # type: ignore
            device = "cuda"

    def make_worker():
        if fake_work == "none":
            def do_work_none() -> float:
                return 0.0
            return do_work_none

        if fake_work == "sleep":
            def do_work_sleep() -> float:
                t0 = _now_s()
                time.sleep(float(cfg["work_ms"]) / 1000.0)
                return float(_now_s() - t0)
            return do_work_sleep

        # matmul
        if torch is None:
            raise RuntimeError("fake-work=matmul 需要 torch；或者改用 --fake-work sleep")
        size = int(cfg["matmul_size"])
        dev = torch.device(device)  # type: ignore
        dtype = torch.float16 if device == "cuda" else torch.float32  # type: ignore
        a = torch.randn((size, size), device=dev, dtype=dtype)  # type: ignore
        b = torch.randn((size, size), device=dev, dtype=dtype)  # type: ignore
        if device == "cuda":
            starter = torch.cuda.Event(enable_timing=True)  # type: ignore
            ender = torch.cuda.Event(enable_timing=True)  # type: ignore

            def do_work_mm() -> float:
                starter.record()
                _ = a @ b
                ender.record()
                torch.cuda.synchronize()  # type: ignore
                ms = starter.elapsed_time(ender)
                return float(ms / 1000.0)
            return do_work_mm

        def do_work_mm_cpu() -> float:
            t0 = _now_s()
            _ = a @ b
            return float(_now_s() - t0)
        return do_work_mm_cpu

    try:
        do_work = make_worker()
    except Exception as e:
        return {"ok": False, "error": str(e)}

    by_workers: list[dict[str, Any]] = []
    for w in cfg["workers_list"]:
        w = int(w)
        try:
            _log(f"[M3] backend={backend} workers={w} starting ...")
            if backend == "lerobot":
                def make_it():
                    return _make_m1_iterator_lerobot(
                        lerobot_data_root=str(cfg["lerobot_data_root"]),
                        lerobot_chunk_id=int(cfg["lerobot_chunk_id"]),
                        start_episode=int(cfg["start_episode"]),
                        num_episodes=int(cfg["num_episodes"]),
                        max_steps=int(cfg["max_steps"]),
                        batch_size=int(cfg["batch_size"]),
                        num_workers=w,
                        prefetch=int(cfg["prefetch"]),
                        shuffle=bool(cfg["shuffle"]),
                        seed=int(cfg["seed"]),
                        batch_format="stack",  # M3 需要 stack 才能做 align
                        images=bool(cfg.get("images", False)),
                        decoded_cache_dir=str(cfg.get("decoded_cache_dir", "")),
                        decoded_cache_readonly=bool(cfg.get("decoded_cache_readonly", False)),
                        profile_dataloader=profile_dataloader,
                    )
            elif backend == "rlds":
                def make_it():
                    return _make_m1_iterator_rlds(
                        rlds_dataset_dir=str(cfg["rlds_dataset_dir"]),
                        start_episode=int(cfg["start_episode"]),
                        num_episodes=int(cfg["num_episodes"]),
                        max_steps=int(cfg["max_steps"]),
                        batch_size=int(cfg["batch_size"]),
                        num_workers=w,
                        prefetch=int(cfg["prefetch"]),
                        shuffle=bool(cfg["shuffle"]),
                        seed=int(cfg["seed"]),
                        batch_format="stack",
                        images=bool(cfg.get("images", False)),
                        profile_dataloader=profile_dataloader,
                    )
            else:
                return {"ok": False, "error": f"unknown backend: {backend}"}

            def batch_meta_fn(batch):
                imgs = batch.get("images") if isinstance(batch, dict) else None
                if not isinstance(imgs, dict):
                    return {"bytes_per_step_images": 0, "num_cams": 0}
                total = 0
                cams = 0
                for _k, v in imgs.items():
                    if v is None:
                        continue
                    try:
                        total += int(getattr(v, "nbytes"))
                        cams += 1
                    except Exception:
                        pass
                bsz = int(batch.get("action").shape[0]) if isinstance(batch, dict) and "action" in batch else None
                bps = int(total // bsz) if bsz and bsz > 0 else None
                return {"bytes_per_step_images": bps, "num_cams": cams}

            bench = _run_m3_benchmark(
                make_iterator=make_it,
                iters=int(cfg["iters"]),
                warmup=int(cfg["warmup"]),
                repeats=int(effective_repeats),
                do_align=_align_step_batch_raw_to_canonical,
                do_work=do_work,
                device=device,
                batch_meta_fn=batch_meta_fn,
                reuse_iterator_across_repeats=(backend == "rlds" and bool(allow_rlds_repeats) and int(effective_repeats) > 1),
            )
            mean_total = float(bench["best"]["total_time_s"]["mean_s"] or 0.0) if bench.get("best") else 0.0
            itps = (1.0 / mean_total) if mean_total > 0 else None
            by_workers.append(
                {
                    "workers": w,
                    "ok": True,
                    "device": device,
                    "throughput": {"iters_per_s": itps},
                    **bench,
                }
            )
            _log(f"[M3] backend={backend} workers={w} done")
            if backend == "rlds":
                try:
                    import gc

                    gc.collect()
                except Exception:
                    pass
                try:
                    import tensorflow as tf  # type: ignore

                    tf.keras.backend.clear_session()
                except Exception:
                    pass
        except Exception as e:
            by_workers.append({"workers": w, "ok": False, "error": str(e), "device": device})
            _log(f"[M3] backend={backend} workers={w} FAILED: {e}")

    out = {"ok": True, "mode": "m3", "backend": backend, "device": device, "by_workers": by_workers}
    if note:
        out["note"] = note
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="对 RLDS vs LeRobot 做 dataload/align benchmark（支持 M1/M2/M3 三段拆分）。")
    parser.add_argument(
        "--bench",
        type=str,
        default="legacy",
        choices=["legacy", "m1", "m2", "m3"],
        help="benchmark 形式：legacy=旧版 episode-level；m1=Loader-only；m2=Align-only（统一 raw）；m3=End-to-end（Loader+Align+fake work）。",
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否把结果落盘到 --save-root（默认开启，便于后续画曲线/对比）。",
    )
    parser.add_argument(
        "--save-root",
        type=str,
        default=str((Path(__file__).absolute().parent / "exports" / "benchmarks").absolute()),
        help="结果落盘根目录（默认：exports/benchmarks）。",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="可选：本次运行标签，会体现在输出目录名里（建议写你对比用的关键信息，例如 env/commit/params）。",
    )
    # legacy 模式：沿用旧参数（兼容你之前的用法）
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["both", "rlds", "lerobot"],
        help="legacy 模式下使用：测 rlds/lerobot/both",
    )
    # M1/M2/M3：建议一次只跑一个后端（环境经常不同）
    parser.add_argument(
        "--backend",
        type=str,
        default="lerobot",
        choices=["rlds", "lerobot"],
        help="m1/m2/m3 模式下使用：选择数据后端（通常两边在不同环境里，建议分别跑）。",
    )

    # common params (统一一套)
    parser.add_argument("--start-episode", type=int, default=0, help="episode 起始 id（两边都用同一个）")
    parser.add_argument("--num-episodes", type=int, default=100, help="episode 数量（两边一致）")
    parser.add_argument("--max-steps", type=int, default=128, help="每条 episode 读取的最大步数/帧数（两边一致）")
    parser.add_argument(
        "--images",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否读取图像 observation（更慢、更占内存；两边一致）。",
    )
    parser.add_argument(
        "--decoded-cache-dir",
        type=str,
        default="",
        help=(
            "m1/m3：decoded frame 文件系统 cache 目录（仅对 backend=lerobot 且 --images 生效）。"
            "开启后：若某帧三路相机的 .npy 都已存在，则走 hf_dataset + np.load，完全跳过视频解码；"
            "若缺失则正常解码并 best-effort 写入 cache（除非开启 --decoded-cache-readonly）。"
        ),
    )
    parser.add_argument(
        "--decoded-cache-readonly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="m1/m3：decoded-cache-dir 开启时是否只读（只命中读取，不写入缺失项）。",
    )
    parser.add_argument("--warmup", type=int, default=1, help="预热轮数（不计入结果）")
    parser.add_argument("--repeats", type=int, default=3, help="重复次数，取最快一轮作为 best")

    # M1/M3：Loader（step-level batch）
    parser.add_argument("--batch-size", type=int, default=128, help="m1/m3：batch size（按 step/frame 批处理）")
    parser.add_argument("--iters", type=int, default=200, help="m1/m3：测量迭代次数（每次=取一个 batch）")
    parser.add_argument(
        "--workers-list",
        type=str,
        default="0,2,4,8",
        help="m1/m3：scaling 曲线，逗号分隔（LeRobot=DataLoader num_workers；RLDS=tf.data map num_parallel_calls）。",
    )
    parser.add_argument(
        "--shuffle",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="m1/m3：是否 shuffle（注意：shuffle 会显著影响 cache/顺序，结论要单独看）。",
    )
    parser.add_argument("--seed", type=int, default=0, help="m1/m3：shuffle 随机种子（尽量可复现）")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=2,
        help="m1/m3：prefetch（LeRobot=DataLoader prefetch_factor；RLDS=tf.data prefetch buffer）。",
    )
    parser.add_argument(
        "--batch-format",
        type=str,
        default="stack",
        choices=["stack", "list"],
        help="m1/m3：batch 形成方式：stack=把字段 stack 成 ndarray；list=只聚合成 list（更接近纯取样开销）。",
    )
    parser.add_argument(
        "--profile-dataloader",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "m1/m3：输出 dataload 分段计时（best-effort）。"
            "LeRobot：统计 sample_fetch/extract/image_convert/collate；"
            "RLDS：统计 getnext/to_numpy，并附带 tf.data StatsAggregator 摘要（含 flatten/map/batch/prefetch 结构）。"
        ),
    )
    parser.add_argument(
        "--rlds-allow-repeats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "m1/m3：默认为了避免 TFDS/tf.data 反复创建 iterator 导致内存累积（可能 OOM），"
            "当 backend=rlds 且 repeats>1 时会强制把 repeats 降为 1。"
            "若你需要更稳的尾部指标（P99），可开启该开关：允许 repeats>1，且会复用同一个 iterator across repeats。"
        ),
    )

    # M2：统一 raw cache + align-only
    parser.add_argument(
        "--raw-cache-dir",
        type=str,
        default=str((Path(__file__).absolute().parent / "exports" / "raw_cache").absolute()),
        help="m2：统一 raw cache 目录（会写 raw_v1/episode_XXXXXX/...）。",
    )
    parser.add_argument(
        "--m2-phase",
        type=str,
        default="align",
        choices=["dump", "align", "both"],
        help="m2：dump=只生成 raw；align=只跑 align（要求 raw 已存在）；both=先 dump 再 align。",
    )
    parser.add_argument(
        "--aligned-out-dir",
        type=str,
        default="",
        help="m2：可选，把 align 输出落盘到该目录；为空则只在内存里跑以测 align 开销。",
    )

    # M3：模拟训练计算（用于 GPU idle / 端到端）
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="m3：fake work 设备（auto=有 cuda 就用 cuda）。",
    )
    parser.add_argument(
        "--fake-work",
        type=str,
        default="matmul",
        choices=["none", "matmul", "sleep"],
        help="m3：模拟训练计算：none=不做计算；matmul=矩阵乘；sleep=纯 sleep。",
    )
    parser.add_argument("--work-ms", type=float, default=2.0, help="m3：fake-work=sleep 时每步 sleep 毫秒")
    parser.add_argument("--matmul-size", type=int, default=2048, help="m3：fake-work=matmul 时方阵边长（越大越重）")

    # lerobot
    parser.add_argument(
        "--lerobot-data-root",
        type=str,
        default="/home/haiz/Projects/VLA/data/droid_lerobot",
        help="LeRobot 数据集根目录（包含 meta/ data/ videos/）",
    )
    parser.add_argument("--lerobot-chunk-id", type=int, default=0, help="LeRobot chunk id（chunk0 对应 0..999）")

    # rlds
    parser.add_argument(
        "--rlds-dataset-dir",
        type=str,
        default="/home/haiz/Projects/VLA/data/droid_rlds_small/droid/1.0.0",
        help="TFDS builder_from_directory 的目录",
    )
    parser.add_argument(
        "--rlds-index-by-filepath",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "legacy bench：若你的 RLDS 数据集在生成/分片时乱序，导致 RLDS 的 episode 顺序 != episode_index，"
            "可开启该选项：按 episode_metadata.file_path 解析 episode_000123.parquet 中的 123 来对齐。"
        ),
    )

    args = parser.parse_args()

    # legacy：保持旧逻辑（episode-level）
    if str(args.bench) == "legacy":
        cfg = BenchConfig(
            start_episode=int(args.start_episode),
            num_episodes=int(args.num_episodes),
            max_steps=int(args.max_steps),
            images=bool(args.images),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
            lerobot_data_root=str(args.lerobot_data_root),
            lerobot_chunk_id=int(args.lerobot_chunk_id),
            rlds_dataset_dir=str(args.rlds_dataset_dir),
            rlds_index_by_file_path=bool(args.rlds_index_by_filepath),
        )

        out: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "bench": "legacy",
            "config": cfg.__dict__,
            "results": {},
        }
        if args.mode in ("both", "rlds"):
            out["results"]["rlds"] = bench_rlds(cfg)
        if args.mode in ("both", "lerobot"):
            out["results"]["lerobot"] = bench_lerobot(cfg)
        if bool(args.save):
            out["saved"] = save_benchmark_outputs(out_obj=out, save_root=str(args.save_root), run_name=str(args.run_name))
            try:
                if isinstance(out.get("saved"), dict) and bool(out["saved"].get("ok", False)):
                    run_dir = Path(str(out["saved"].get("run_dir", "")))
                    _log(f"[EXPORT] run_dir={run_dir}")
                    for name in ["result.json", "meta.json", "by_workers.jsonl", "by_workers.csv", "core_metrics.json"]:
                        p = run_dir / name
                        if p.exists():
                            _log(f"[EXPORT] {name.replace('.', '_')}={p}")
            except Exception:
                pass
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    # M1/M2/M3：三段式 benchmark
    workers_list = _parse_int_list(str(args.workers_list)) or [0, 2, 4, 8]
    seed = int(args.seed)
    try:
        import random

        random.seed(seed)
    except Exception:
        pass
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except Exception:
        pass

    cfg2: dict[str, Any] = {
        "bench": str(args.bench),
        "backend": str(args.backend),
        "start_episode": int(args.start_episode),
        "num_episodes": int(args.num_episodes),
        "max_steps": int(args.max_steps),
        "images": bool(args.images),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "batch_size": int(args.batch_size),
        "iters": int(args.iters),
        "workers_list": workers_list,
        "shuffle": bool(args.shuffle),
        "seed": seed,
        "prefetch": int(args.prefetch),
        "batch_format": str(args.batch_format),
        "profile_dataloader": bool(args.profile_dataloader),
        "rlds_allow_repeats": bool(args.rlds_allow_repeats),
        "raw_cache_dir": str(args.raw_cache_dir),
        "m2_phase": str(args.m2_phase),
        "aligned_out_dir": str(args.aligned_out_dir),
        "device": str(args.device),
        "fake_work": str(args.fake_work),
        "work_ms": float(args.work_ms),
        "matmul_size": int(args.matmul_size),
        "lerobot_data_root": str(args.lerobot_data_root),
        "lerobot_chunk_id": int(args.lerobot_chunk_id),
        "rlds_dataset_dir": str(args.rlds_dataset_dir),
        "decoded_cache_dir": str(args.decoded_cache_dir),
        "decoded_cache_readonly": bool(args.decoded_cache_readonly),
    }

    results: dict[str, Any]
    bench = str(args.bench)
    if bench == "m1":
        results = run_m1_loader_only(cfg2)
    elif bench == "m2":
        phase = str(args.m2_phase)
        dump_res = None
        align_res = None
        if phase in ("dump", "both"):
            dump_res = dump_raw_cache(cfg2)
        if phase in ("align", "both"):
            cfg2_align = dict(cfg2)
            if isinstance(dump_res, dict) and isinstance(dump_res.get("dumped_episodes"), list):
                cfg2_align["m2_episode_dirs"] = list(dump_res["dumped_episodes"])
            align_res = run_m2_align_only(cfg2_align)
        results = {"ok": True, "dump": dump_res, "align": align_res}
        # 如果任一阶段失败，整体 ok=false
        if (dump_res is not None and not bool(dump_res.get("ok", False))) or (align_res is not None and not bool(align_res.get("ok", False))):
            results["ok"] = False
    elif bench == "m3":
        results = run_m3_end_to_end(cfg2)
    else:
        results = {"ok": False, "error": f"unknown bench: {bench}"}

    out2: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bench": bench,
        "backend": str(args.backend),
        "config": cfg2,
        "results": results,
    }
    # 最终口径：5 个核心指标（主要针对 m1/m3；m2 以 episodes 为单位，仍保留原 stats）
    try:
        if isinstance(results, dict) and isinstance(results.get("by_workers"), list) and bench in ("m1", "m3"):
            out2["core_metrics"] = _compute_core_metrics_for_workers(
                bench=bench,
                backend=str(args.backend),
                cfg=cfg2,
                by_workers=list(results["by_workers"]),
            )
    except Exception:
        pass
    if bool(args.save):
        out2["saved"] = save_benchmark_outputs(out_obj=out2, save_root=str(args.save_root), run_name=str(args.run_name))
        try:
            if isinstance(out2.get("saved"), dict) and bool(out2["saved"].get("ok", False)):
                run_dir = Path(str(out2["saved"].get("run_dir", "")))
                _log(f"[EXPORT] run_dir={run_dir}")
                for name in ["result.json", "meta.json", "by_workers.jsonl", "by_workers.csv", "core_metrics.json"]:
                    p = run_dir / name
                    if p.exists():
                        _log(f"[EXPORT] {name.replace('.', '_')}={p}")
        except Exception:
            pass
    print(json.dumps(out2, ensure_ascii=False, indent=2))
    return


if __name__ == "__main__":
    main()


