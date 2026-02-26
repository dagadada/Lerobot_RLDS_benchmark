import argparse
import json
from datetime import datetime
from pathlib import Path


EXPORT_ROOT_DEFAULT = (Path(__file__).absolute().parent / "exports" / "lerobot").absolute()

def _load_info_json(dataset_root: Path) -> dict:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"找不到 {info_path}（确认你传的是 LeRobot 数据集根目录）")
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


def _summarize_value(v) -> dict:
    # torch.Tensor（可选依赖）
    try:
        import torch  # type: ignore

        if isinstance(v, torch.Tensor):
            return {
                "type": "torch.Tensor",
                "dtype": str(v.dtype),
                "shape": list(v.shape),
                "device": str(v.device),
            }
    except Exception:
        pass

    # numpy.ndarray（可选依赖）
    try:
        import numpy as np  # type: ignore

        if isinstance(v, np.ndarray):
            return {"type": "numpy.ndarray", "dtype": str(v.dtype), "shape": list(v.shape)}
    except Exception:
        pass

    if isinstance(v, (str, int, float, bool)) or v is None:
        return {"type": type(v).__name__, "value": v}

    if isinstance(v, (list, tuple)):
        return {
            "type": type(v).__name__,
            "len": len(v),
            "elem_type": type(v[0]).__name__ if len(v) > 0 else None,
        }

    if isinstance(v, dict):
        return {"type": "dict", "keys_count": len(v)}

    return {"type": str(type(v))}


def _tensor_to_numpy(x):
    try:
        import torch  # type: ignore

        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return x


def _chw_float01_to_uint8_hwc(x):
    """
    期待输入为 float32 CHW 且范围 [0,1]（LeRobot 默认返回）
    输出 uint8 HWC，方便可视化/压缩存储
    """
    import numpy as np  # type: ignore

    arr = _tensor_to_numpy(x)
    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"expect 3D CHW image, got shape={arr.shape}")
    # CHW -> HWC
    arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="加载本地 LeRobot 数据集，并按 chunk 只加载一部分 episodes。")
    parser.add_argument(
        "--data-root",
        type=str,
        default="/home/haiz/Projects/VLA/data/droid_lerobot",
        help="本地 LeRobot 数据集根目录（包含 meta/ data/ videos/）",
    )
    parser.add_argument(
        "--chunk-id",
        type=int,
        default=1,
        help="要加载的 chunk 编号：1 -> chunk-001；如果你想加载 chunk-000 这里填 0",
    )
    parser.add_argument(
        "--print-sample-keys",
        action="store_true",
        help="额外打印 dataset[0] 的 keys（用于快速 sanity check）",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=str(EXPORT_ROOT_DEFAULT),
        help="把本次运行的完整输出写入该目录（会自动创建子目录）。默认：exports/lerobot",
    )
    parser.add_argument(
        "--export-name",
        type=str,
        default="",
        help="导出子目录名（为空则用时间戳）。建议比如：run1 / debug / chunk001",
    )
    parser.add_argument(
        "--export-episodes",
        type=int,
        default=0,
        help="导出前 N 条 episode 的“喂给模型的数据”（npz/json）。0 表示不导出。",
    )
    parser.add_argument(
        "--max-frames-per-episode",
        type=int,
        default=128,
        help="每条 episode 最多导出多少帧（避免导出过大）。",
    )
    parser.add_argument(
        "--export-images",
        action="store_true",
        help="是否把三路图像也导出到 npz（会很大，且需要解码视频）。",
    )
    parser.add_argument(
        "--align-export",
        action="store_true",
        help="在导出 episodes 后，再额外写一份 canonical 对齐格式到 exports/aligned/lerobot（便于和 RLDS 输出对齐）。",
    )
    parser.add_argument(
        "--align-dir",
        type=str,
        default=str((Path(__file__).absolute().parent / "exports" / "aligned").absolute()),
        help="对齐格式的导出根目录（默认：exports/aligned）。实际会写到其下的 lerobot/ 子目录。",
    )
    args = parser.parse_args()

    dataset_root = Path(args.data_root)
    info = _load_info_json(dataset_root)
    chunk_size = int(info.get("chunks_size", 1000))
    total_episodes = int(info["total_episodes"])
    episodes = _episode_range_for_chunk(chunk_id=args.chunk_id, chunk_size=chunk_size, total_episodes=total_episodes)

    try:
        # 不同版本的 lerobot 可能模块路径略有不同，这里做一个兼容导入
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
        except Exception:  # pragma: no cover
            from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore
    except ModuleNotFoundError as e:
        raise SystemExit(
            "未安装 lerobot。请先安装（推荐 Python 3.10 环境 + ffmpeg）：\n"
            "  conda create -n lerobot python=3.10 -y\n"
            "  conda activate lerobot\n"
            "  conda install -c conda-forge ffmpeg -y\n"
            "  pip install lerobot\n"
        ) from e

    # 关键点：我们不改数据目录，只是限制 episodes 范围达到“只加载某个 chunk”的效果
    # 注意：LeRobotDataset 的 repo_id / root 语义在不同版本会略有差异，这里记录一下即将调用的参数
    dataset = LeRobotDataset(str(dataset_root), episodes=episodes)

    export_root = Path(args.export_dir)
    export_tag = args.export_name.strip() or datetime.now().isoformat(timespec="seconds").replace(":", "-")
    export_run_dir = (export_root / f"chunk_{args.chunk_id:03d}" / export_tag).absolute()
    export_run_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def out(*parts) -> None:
        line = " ".join(str(p) for p in parts)
        print(line)
        lines.append(line)

    out("dataset_root:", str(dataset_root))
    out("chunk_id:", args.chunk_id)
    out("chunk_size:", chunk_size)
    out("episodes:", f"{episodes[0]}..{episodes[-1]} (count={len(episodes)})")

    # LeRobotDataset 的字段在不同版本可能略有不同，这里只做最稳妥的检查
    dataset_len = None
    try:
        dataset_len = len(dataset)
        out("len(dataset):", dataset_len)
    except Exception:
        pass

    if args.print_sample_keys:
        sample = dataset[0]
        if hasattr(sample, "keys"):
            keys = sorted(list(sample.keys()))
            out("sample keys:", keys)

            # 额外把 sample 的 schema（dtype/shape/type）写到文件，便于后续对齐字段
            sample_schema = {k: _summarize_value(sample[k]) for k in keys}
            (export_run_dir / "sample_schema.json").write_text(
                json.dumps(sample_schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        else:
            out("sample type:", type(sample))

    # 写出“完整输出”和总结信息到 exports/lerobot
    (export_run_dir / "output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "dataset_root": str(dataset_root),
        "chunk_id": int(args.chunk_id),
        "chunk_size": int(chunk_size),
        "episodes_first": int(episodes[0]),
        "episodes_last": int(episodes[-1]),
        "episodes_count": int(len(episodes)),
        "len_dataset": int(dataset_len) if dataset_len is not None else None,
        "export_run_dir": str(export_run_dir),
    }
    (export_run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    out("[EXPORT] export_run_dir:", str(export_run_dir))
    out("[EXPORT] output_txt:", str(export_run_dir / "output.txt"))
    out("[EXPORT] summary_json:", str(export_run_dir / "summary.json"))
    if (export_run_dir / "sample_schema.json").exists():
        out("[EXPORT] sample_schema_json:", str(export_run_dir / "sample_schema.json"))

    # 导出“最终喂给模型的数据”（受控：按 episode + max_frames）
    if args.export_episodes > 0:
        import numpy as np  # type: ignore
        aligned_root = None
        if args.align_export:
            aligned_root = Path(args.align_dir).absolute() / "lerobot"
            aligned_root.mkdir(parents=True, exist_ok=True)
            from aligned_export import align_episode_dir_from_lerobot  # local import

        episodes_to_export = episodes[: args.export_episodes]

        eps_dir = export_run_dir / "episodes"
        eps_dir.mkdir(parents=True, exist_ok=True)

        out("[EXPORT_DATA] exporting episodes:", episodes_to_export)
        out("[EXPORT_DATA] max_frames_per_episode:", args.max_frames_per_episode)
        out("[EXPORT_DATA] export_images:", bool(args.export_images))

        # 官方方式：使用 episode_data_index 直接定位某条 episode 的 frame 索引范围 [from, to)
        # - export_images=True : 用 dataset[idx]（会按 timestamp 从视频抽帧解码，较慢但语义完整）
        # - export_images=False: 用 dataset.hf_dataset[idx]（只读张量字段，避免触发视频解码）
        if not hasattr(dataset, "episode_data_index"):
            raise RuntimeError("当前 LeRobotDataset 不包含 episode_data_index，无法按官方方式直接定位 episode 帧范围。")
        if (not args.export_images) and not hasattr(dataset, "hf_dataset"):
            raise RuntimeError("当前 LeRobotDataset 不包含 hf_dataset，无法在 export_images=False 时避免视频解码。")

        collected: dict[int, list[dict]] = {}
        for ep in episodes_to_export:
            ep = int(ep)
            try:
                from_idx = int(_tensor_to_numpy(dataset.episode_data_index["from"][ep]).item())
                to_idx = int(_tensor_to_numpy(dataset.episode_data_index["to"][ep]).item())
            except Exception as e:
                raise RuntimeError(f"无法从 episode_data_index 读取 episode={ep} 的 [from,to) 范围") from e

            end_idx = min(to_idx, from_idx + int(args.max_frames_per_episode))
            if end_idx <= from_idx:
                collected[ep] = []
                out(f"[EXPORT_DATA] episode_{ep:06d}: empty range from={from_idx} to={to_idx}")
                continue

            samples: list[dict] = []
            for idx in range(from_idx, end_idx):
                s = dataset[idx] if args.export_images else dataset.hf_dataset[idx]
                # double-check: ensure we don't accidentally mix episodes
                ep2 = int(_tensor_to_numpy(s["episode_index"]).item())
                if ep2 != ep:
                    raise RuntimeError(
                        f"episode_data_index 不一致：expected ep={ep} but got ep={ep2} at idx={idx} "
                        f"(from={from_idx}, to={to_idx})"
                    )
                samples.append(s)
            collected[ep] = samples
            out(f"[EXPORT_DATA] collected episode_{ep:06d}: frames={len(samples)} idx_range=[{from_idx},{end_idx})")

        exported_index = []
        for ep in episodes_to_export:
            ep = int(ep)
            samples = collected[ep]
            ep_out_dir = eps_dir / f"episode_{ep:06d}"
            ep_out_dir.mkdir(parents=True, exist_ok=True)

            if not samples:
                out(f"[EXPORT_DATA] episode_{ep:06d}: no samples collected (unexpected)")
                continue

            # 组装张量（跟你实际喂模型的 key 对齐）
            def stack_key(key: str, dtype=None):
                xs = []
                for s in samples:
                    v = _tensor_to_numpy(s[key])
                    v = np.asarray(v)
                    if v.ndim == 0:
                        v = v.reshape(1)
                    if dtype is not None:
                        v = v.astype(dtype, copy=False)
                    xs.append(v)
                return np.stack(xs, axis=0)

            tensors = {
                "action": stack_key("action", np.float32),                 # [T,7]
                "observation.state": stack_key("observation.state", np.float32),  # [T,8]
                "timestamp": stack_key("timestamp", np.float32).reshape(-1),       # [T]
                "frame_index": stack_key("frame_index", np.int64).reshape(-1),     # [T]
                "episode_index": stack_key("episode_index", np.int64).reshape(-1), # [T]
                "index": stack_key("index", np.int64).reshape(-1),                 # [T]
                "task_index": stack_key("task_index", np.int64).reshape(-1),       # [T]
            }

            # task：通常 per-episode 固定，这里取第一条
            task = ""
            try:
                task = samples[0].get("task", "")  # __getitem__ path
            except Exception:
                task = ""
            # If we used hf_dataset rows, add task string from meta + task_index
            if not task and hasattr(dataset, "meta") and hasattr(dataset.meta, "tasks"):
                try:
                    ti = int(_tensor_to_numpy(samples[0]["task_index"]).item())
                    tasks = list(getattr(dataset.meta, "tasks"))
                    if 0 <= ti < len(tasks):
                        task = str(tasks[ti])
                except Exception:
                    pass
            if not isinstance(task, str):
                task = str(task)

            if args.export_images:
                # 存 uint8 HWC，体积更小且便于可视化
                img_keys = [
                    "observation.images.exterior_image_1_left",
                    "observation.images.exterior_image_2_left",
                    "observation.images.wrist_image_left",
                ]
                for k in img_keys:
                    imgs = [_chw_float01_to_uint8_hwc(s[k]) for s in samples]
                    tensors[k] = np.stack(imgs, axis=0)  # [T,H,W,C] uint8

            meta = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "dataset_root": str(dataset_root),
                "chunk_id": int(args.chunk_id),
                "episode_index": ep,
                "frames_exported": int(len(samples)),
                "keys_exported": sorted(list(tensors.keys())) + ["task"],
                "note": "tensors.npz 的 key 就是你喂给模型时 dataset[i] 里的字段名；若 export_images=True，图像为 uint8 HWC。",
            }

            (ep_out_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            (ep_out_dir / "task.json").write_text(
                json.dumps({"task": task}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            np.savez_compressed(ep_out_dir / "tensors.npz", **tensors)

            out(f"[EXPORT_DATA] episode_{ep:06d}: frames={len(samples)} dir={ep_out_dir}")

            if aligned_root is not None:
                aligned_ep_dir = align_episode_dir_from_lerobot(
                    lerobot_episode_dir=ep_out_dir,
                    aligned_root=aligned_root,
                )
                out(f"[ALIGN] episode_{ep:06d} -> {aligned_ep_dir}")
            exported_index.append(
                {
                    "episode_index": ep,
                    "frames_exported": int(len(samples)),
                    "dir": str(ep_out_dir),
                    "meta_json": str(ep_out_dir / "meta.json"),
                    "task_json": str(ep_out_dir / "task.json"),
                    "tensors_npz": str(ep_out_dir / "tensors.npz"),
                }
            )

        (export_run_dir / "export_index.json").write_text(
            json.dumps(
                {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "episodes_requested": [int(e) for e in episodes_to_export],
                    "max_frames_per_episode": int(args.max_frames_per_episode),
                    "export_images": bool(args.export_images),
                    "episodes_exported": exported_index,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        out("[EXPORT_DATA] export_index_json:", str(export_run_dir / "export_index.json"))


if __name__ == "__main__":
    main()