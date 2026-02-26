from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

# 默认：本地 TFDS 数据目录（已包含 dataset_info.json / features.json / tfrecord shards）
DATASET_DIR_DEFAULT = "/home/haiz/Projects/VLA/data/droid_rlds_small/droid/1.0.0"

# 默认导出根目录：exports/Rlds（在本脚本同级目录下）
# 注意：这里用 absolute() 保留 /home/... 路径形式（resolve() 可能跟随挂载/软链变成 /mnt/data/...）
EXPORT_ROOT_DEFAULT = (Path(__file__).absolute().parent / "exports" / "Rlds").absolute()

# 默认导出配置
NUM_EPISODES_DEFAULT = 1          # 导出多少条 episode
MAX_STEPS_PER_EP_DEFAULT = 128    # 每条 episode 导出多少步；None 表示导出完整 episode（可能很大）
DECODE_IMAGES_DEFAULT = True      # TFDS 是否解码图像（True=默认解码；False=SkipDecoding 源头跳过）
IMAGE_FORMAT_DEFAULT = "uint8_hwc"  # 图像张量保存格式：uint8_hwc（默认）/ lerobot（float32 chw [0,1]）


def _decode_if_bytes(x) -> str:
    if isinstance(x, (bytes, bytearray)):
        return x.decode("utf-8", errors="replace")
    return str(x)


def _to_jsonable(x):
    """
    把 tfds.as_numpy / numpy 标量 / bytes 转成可 json 序列化的 python 对象。
    目标是“尽量通用”，不依赖某个 RLDS 数据集的私有字段结构。
    """
    if x is None:
        return None
    # numpy 标量
    if isinstance(x, np.generic):
        return x.item()
    # bytes / str
    if isinstance(x, (bytes, bytearray, str)):
        return _decode_if_bytes(x)
    # dict / list / tuple
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    # numpy array
    if isinstance(x, np.ndarray):
        # 对 meta 来说大数组没必要展开，保留 shape/dtype 提示更靠谱
        return {"dtype": str(x.dtype), "shape": list(x.shape)}
    return str(x)


def _is_hwc_image(arr: np.ndarray) -> bool:
    arr = np.asarray(arr)
    return arr.ndim == 3 and arr.shape[-1] in (1, 3, 4) and arr.shape[0] >= 16 and arr.shape[1] >= 16


def _is_chw_image(arr: np.ndarray) -> bool:
    arr = np.asarray(arr)
    return arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[1] >= 16 and arr.shape[2] >= 16


def _image_to_uint8_hwc(arr: np.ndarray) -> np.ndarray:
    """
    RLDS 里图像通常已经是 uint8 HWC；如果是 float，则尽量按常见约定转成 uint8：
    - max<=1 视为 [0,1] -> *255
    - 其他情况视为 [0,255] -> clip
    """
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return a
    if a.dtype in (np.float16, np.float32, np.float64):
        a32 = a.astype(np.float32, copy=False)
        mx = float(np.nanmax(a32)) if a32.size > 0 else 0.0
        if mx <= 1.0 + 1e-3:
            a32 = a32 * 255.0
        a32 = np.clip(a32, 0.0, 255.0)
        return (a32 + 0.5).astype(np.uint8)
    # 其他整型：直接 clip 到 [0,255]
    return np.clip(a, 0, 255).astype(np.uint8)


def _image_chw_to_uint8_hwc(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3:
        raise ValueError(f"expect 3D image, got shape={a.shape}")
    # CHW -> HWC
    a = np.transpose(a, (1, 2, 0))
    return _image_to_uint8_hwc(a)


def _image_to_lerobot_float01_chw(arr: np.ndarray) -> np.ndarray:
    """
    对齐 `lerobotdataloader.py` / LeRobotDataset 的常见输出语义：
    - float32
    - CHW
    - 范围 [0, 1]
    """
    a = np.asarray(arr)
    if _is_hwc_image(a):
        u8 = _image_to_uint8_hwc(a)
        f = u8.astype(np.float32) / 255.0
        return np.transpose(f, (2, 0, 1))  # HWC -> CHW
    if _is_chw_image(a):
        if a.dtype == np.uint8:
            return a.astype(np.float32) / 255.0
        if a.dtype in (np.float16, np.float32, np.float64):
            a32 = a.astype(np.float32, copy=False)
            mx = float(np.nanmax(a32)) if a32.size > 0 else 0.0
            # 兼容少量数据把图像保存成 [0,255] float 的情况
            if mx > 1.0 + 1e-3:
                a32 = a32 / 255.0
            return np.clip(a32, 0.0, 1.0)
        # 其他整型：先 clip 再归一化
        return (np.clip(a, 0, 255).astype(np.float32)) / 255.0
    raise ValueError(f"not an image-like array, shape={a.shape} dtype={a.dtype}")


def _stack(xs: list[np.ndarray]) -> np.ndarray:
    if not xs:
        return np.asarray([])
    return np.stack(xs, axis=0)


def export_rlds_to_dir(
    *,
    dataset_dir: str,
    export_root: Path,
    start_episode: int,
    num_episodes: int,
    max_steps_per_ep: int | None,
    export_images: bool,
    decode_images: bool,
    image_format: str,
) -> None:
    """
    导出“真正的张量文件”到 exports/Rlds 下（不做预览、不写日志）：
    - exports/Rlds/episode_000000/meta.json
    - exports/Rlds/episode_000000/tensors.npz
    - exports/Rlds/episode_000000/language_instruction.json
    """
    try:
        import tensorflow_datasets as tfds  # type: ignore
    except ModuleNotFoundError as e:
        raise SystemExit(
            "未安装 tensorflow_datasets（TFDS）。请先安装后再运行：\n"
            "  pip install tensorflow-datasets\n"
            "如你使用 conda 环境，确保在同一环境里安装并运行。"
        ) from e

    export_root.mkdir(parents=True, exist_ok=True)

    builder = tfds.builder_from_directory(dataset_dir)

    # 可选：源头跳过 Image 解码（默认不跳过，符合“用官方 decoder 解码”的需求）。
    # 说明：
    # - TFDS 的 decoders 支持用 feature path 指定解码策略；
    # - 我们通过 builder.info.features 自动枚举所有 Image feature 的路径，避免硬编码 key。
    decoders = None
    if not bool(decode_images):
        try:
            image_paths: list[str] = []

            def _collect_image_paths(feat, prefix: str) -> None:
                # FeaturesDict / dict
                if hasattr(tfds.features, "FeaturesDict") and isinstance(feat, tfds.features.FeaturesDict):
                    for k, v in feat.items():
                        p = f"{prefix}/{k}" if prefix else str(k)
                        _collect_image_paths(v, p)
                    return
                if isinstance(feat, dict):
                    for k, v in feat.items():
                        p = f"{prefix}/{k}" if prefix else str(k)
                        _collect_image_paths(v, p)
                    return

                # Sequence（RLDS 的 steps 通常就是 Sequence）
                if hasattr(tfds.features, "Sequence") and isinstance(feat, tfds.features.Sequence):
                    _collect_image_paths(feat.feature, prefix)
                    return

                # Image
                if hasattr(tfds.features, "Image") and isinstance(feat, tfds.features.Image):
                    if prefix:
                        image_paths.append(prefix)
                    return

            _collect_image_paths(builder.info.features, "")
            if image_paths:
                decoders = {p: tfds.decode.SkipDecoding() for p in image_paths}
        except Exception:
            decoders = None

    try:
        ds = builder.as_dataset(split="train", decoders=decoders)
    except Exception:
        ds = builder.as_dataset(split="train")

    if start_episode > 0:
        ds = ds.skip(int(start_episode))

    # 官方/通用做法：不要硬编码 observation key；按实际 step["observation"] 里出现的字段导出。
    # 同时用 tfds.as_numpy 避免逐 step 手写 .numpy()（更贴近 TFDS 推荐用法）。

    for i, episode in enumerate(ds.take(num_episodes)):
        ep_idx = int(start_episode) + int(i)
        ep_dir = export_root / f"episode_{ep_idx:06d}"
        ep_dir.mkdir(parents=True, exist_ok=True)

        # episode metadata：不要硬取某些私有字段（不同 RLDS 数据集差异很大），直接尽量通用地落盘
        episode_meta = {}
        try:
            if "episode_metadata" in episode:
                episode_meta = tfds.as_numpy(episode["episode_metadata"])
        except Exception:
            # 保底：即便 metadata 有问题也不影响 tensors 导出
            episode_meta = {}

        meta = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "dataset_dir": dataset_dir,
            "builder_name": builder.name,
            "builder_version": str(builder.version),
            "split": "train",
            "episode_index": int(ep_idx),
            "decode_images": bool(decode_images),
            "image_format": str(image_format),
            "episode_metadata": _to_jsonable(episode_meta),
        }

        step_ds = episode["steps"]
        if max_steps_per_ep is not None:
            step_ds = step_ds.take(max_steps_per_ep)

        actions: list[np.ndarray] = []
        rewards: list[np.ndarray] = []
        discounts: list[np.ndarray] = []
        is_first: list[np.ndarray] = []
        is_last: list[np.ndarray] = []
        is_terminal: list[np.ndarray] = []
        lang: list[str] = []

        # observation：动态收集，key 写成 observation/<name>，保持与 aligned_export.py 的输入约定一致
        obs_any: dict[str, list[np.ndarray]] = {}

        steps_count = 0
        for step in tfds.as_numpy(step_ds):
            steps_count += 1

            # 统一数值 dtype：float64 -> float32（更贴近训练）
            if "action" in step:
                a = np.asarray(step["action"])
                actions.append(a.astype(np.float32, copy=False))

            if "reward" in step:
                rewards.append(np.asarray(step["reward"]).astype(np.float32, copy=False))
            if "discount" in step:
                discounts.append(np.asarray(step["discount"]).astype(np.float32, copy=False))
            if "is_first" in step:
                is_first.append(np.asarray(step["is_first"]))
            if "is_last" in step:
                is_last.append(np.asarray(step["is_last"]))
            if "is_terminal" in step:
                is_terminal.append(np.asarray(step["is_terminal"]))

            if "language_instruction" in step:
                lang.append(_decode_if_bytes(step["language_instruction"]))
            else:
                lang.append("")

            obs = step.get("observation", {})
            if isinstance(obs, dict):
                for k, v in obs.items():
                    arr = np.asarray(v)
                    # 图像：只在 export_images=True 时导出。
                    # - image_format=uint8_hwc（默认）：导出 uint8 HWC（便于压缩/可视化）
                    # - image_format=lerobot：导出 float32 CHW [0,1]（更贴近 LeRobotDataset 读出来的语义）
                    is_img = _is_hwc_image(arr) or _is_chw_image(arr)
                    if is_img:
                        if not export_images:
                            continue
                        if str(image_format).lower() == "lerobot":
                            arr = _image_to_lerobot_float01_chw(arr)
                        else:
                            arr = _image_to_uint8_hwc(arr) if _is_hwc_image(arr) else _image_chw_to_uint8_hwc(arr)
                    if arr.dtype == np.float64:
                        arr = arr.astype(np.float32)
                    obs_any.setdefault(str(k), []).append(arr)

        meta["steps_count_exported"] = int(steps_count)

        meta_path = ep_dir / "meta.json"
        lang_path = ep_dir / "language_instruction.json"
        tensors_path = ep_dir / "tensors.npz"

        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lang_path.write_text(
            json.dumps(lang, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        tensors: dict[str, np.ndarray] = {
            # 注意：aligned_export.py 期望存在 action；如果源数据缺失这里会得到空数组（后续对齐会报更清晰的错）
            "action": _stack(actions),  # [T,...] float32
        }

        # RLDS 标准字段（缺失则不写，让 aligned_export 去做可控默认）
        if rewards:
            tensors["reward"] = _stack(rewards).reshape(-1).astype(np.float32, copy=False)
        if discounts:
            tensors["discount"] = _stack(discounts).reshape(-1).astype(np.float32, copy=False)
        if is_first:
            tensors["is_first"] = _stack(is_first).reshape(-1).astype(bool, copy=False)
        if is_last:
            tensors["is_last"] = _stack(is_last).reshape(-1).astype(bool, copy=False)
        if is_terminal:
            tensors["is_terminal"] = _stack(is_terminal).reshape(-1).astype(bool, copy=False)

        # observations：统一写 observation/<name>
        for k, v in obs_any.items():
            if v:
                tensors[f"observation/{k}"] = _stack(v)

        np.savez_compressed(tensors_path, **tensors)

        # 明确告诉你“张量输出到哪里了”
        print(f"[EXPORT] episode_dir={ep_dir}")
        print(f"[EXPORT] meta_json={meta_path}")
        print(f"[EXPORT] language_instruction_json={lang_path}")
        print(f"[EXPORT] tensors_npz={tensors_path}")

    print(f"[EXPORT] done episodes={num_episodes} export_root={export_root}")

def main() -> None:
    parser = argparse.ArgumentParser(description="从本地 TFDS RLDS 数据集导出 episode 张量到 npz，并可选对齐到 canonical 格式。")
    parser.add_argument("--dataset-dir", type=str, default=DATASET_DIR_DEFAULT, help="TFDS builder_from_directory 的目录")
    parser.add_argument("--export-dir", type=str, default=str(EXPORT_ROOT_DEFAULT), help="RLDS 原始导出目录（默认：exports/Rlds）")
    parser.add_argument("--num-episodes", type=int, default=NUM_EPISODES_DEFAULT, help="导出多少条 episode")
    parser.add_argument("--start-episode", type=int, default=0, help="从第几个 episode 开始导出（支持分段/断点续跑）")
    parser.add_argument(
        "--max-steps-per-ep",
        type=int,
        default=MAX_STEPS_PER_EP_DEFAULT,
        help="每条 episode 导出多少步（<=0 表示导出完整 episode）",
    )
    # Python<3.9 没有 argparse.BooleanOptionalAction，这里做兼容
    _bool_action = getattr(argparse, "BooleanOptionalAction", None)
    if _bool_action is not None:
        parser.add_argument(
            "--export-images",
            action=_bool_action,
            default=True,
            help="是否导出图像 observation（体积很大；如果被杀死/太慢建议先 --no-export-images）。",
        )
    else:  # pragma: no cover
        parser.add_argument(
            "--export-images",
            dest="export_images",
            action="store_true",
            default=True,
            help="是否导出图像 observation（体积很大）。",
        )
        parser.add_argument(
            "--no-export-images",
            dest="export_images",
            action="store_false",
            help="不导出图像 observation（体积更小，速度更快）。",
        )
    if _bool_action is not None:
        parser.add_argument(
            "--decode-images",
            action=_bool_action,
            default=DECODE_IMAGES_DEFAULT,
            help="是否使用 TFDS 官方 decoder 解码图像。默认开启；如关闭会尝试对所有 TFDS Image feature 使用 SkipDecoding（源头跳过解码）。",
        )
    else:  # pragma: no cover
        parser.add_argument(
            "--decode-images",
            dest="decode_images",
            action="store_true",
            default=DECODE_IMAGES_DEFAULT,
            help="使用 TFDS 官方 decoder 解码图像（默认）。",
        )
        parser.add_argument(
            "--no-decode-images",
            dest="decode_images",
            action="store_false",
            help="尝试对所有 TFDS Image feature 使用 SkipDecoding（源头跳过解码）。",
        )
    parser.add_argument(
        "--image-format",
        type=str,
        default=IMAGE_FORMAT_DEFAULT,
        choices=["uint8_hwc", "lerobot"],
        help="图像张量在 tensors.npz 中的保存格式：uint8_hwc（默认）或 lerobot（float32 CHW，范围[0,1]）。",
    )
    parser.add_argument(
        "--align-export",
        action="store_true",
        help="在导出 RLDS episode 后，再额外写一份 canonical 对齐格式到 exports/aligned/rlds（便于和 LeRobot 输出对齐）。",
    )
    parser.add_argument(
        "--align-dir",
        type=str,
        default=str((Path(__file__).absolute().parent / "exports" / "aligned").absolute()),
        help="对齐格式的导出根目录（默认：exports/aligned）。实际会写到其下的 rlds/ 子目录。",
    )
    args = parser.parse_args()

    export_root = Path(args.export_dir).absolute()
    max_steps = None if args.max_steps_per_ep is None or int(args.max_steps_per_ep) <= 0 else int(args.max_steps_per_ep)

    export_rlds_to_dir(
        dataset_dir=args.dataset_dir,
        export_root=export_root,
        start_episode=int(args.start_episode),
        num_episodes=int(args.num_episodes),
        max_steps_per_ep=max_steps,
        export_images=bool(args.export_images),
        decode_images=bool(args.decode_images),
        image_format=str(args.image_format),
    )

    if args.align_export:
        from aligned_export import align_episode_dir_from_rlds

        aligned_root = Path(args.align_dir).absolute() / "rlds"
        aligned_root.mkdir(parents=True, exist_ok=True)
        # 把刚导出的 episodes 扫一遍做对齐（避免改动 export_rlds_to_dir 的主体逻辑）
        for ep_dir in sorted(export_root.glob("episode_*")):
            if (ep_dir / "tensors.npz").exists():
                out_dir = align_episode_dir_from_rlds(rlds_episode_dir=ep_dir, aligned_root=aligned_root)
                print(f"[ALIGN] {ep_dir.name} -> {out_dir}")


if __name__ == "__main__":
    main()