"""
把 LeRobot / RLDS 两种 episode 导出结果对齐成同一套可训练的 canonical 格式。

对齐后的目录结构（默认）：
exports/aligned/{lerobot|rlds}/episode_000123/
  - meta.json
  - task.json
  - language_instruction.json
  - tensors.npz

canonical tensors.npz keys（尽量固定，缺失则合成/填充）：
  - action: float32 [T,7]
  - observation.state: float32 [T,8]                 # 约定：joint(7)+gripper(1)
  - observation.joint_position: float32 [T,7]
  - observation.gripper_position: float32 [T,1]
  - observation.cartesian_position: float32 [T,6]    # 若源数据没有则填 NaN
  - observation.images.{wrist_image_left|exterior_image_1_left|exterior_image_2_left}: uint8 [T,H,W,3]（可选）
  - reward: float32 [T]           # LeRobot 源数据缺失 -> 全 0
  - discount: float32 [T]         # LeRobot 源数据缺失 -> 全 1
  - is_first/is_last/is_terminal: bool [T]  # LeRobot 源数据缺失 -> 合成
  - timestamp: float32 [T]        # RLDS 源数据缺失 -> 用 frame_index 代替
  - frame_index/index: int64 [T]  # RLDS 源数据缺失 -> arange(T)
  - episode_index/task_index: int64 [T]  # RLDS task_index 缺失 -> 0
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


CANONICAL_VERSION = "v1"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _first_non_empty(xs: list[str]) -> str:
    for s in xs:
        if isinstance(s, str) and s.strip():
            return s
    return ""


def _ensure_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 0:
        return x.reshape(1)
    if x.ndim == 1:
        return x
    raise ValueError(f"expect 1D array, got shape={x.shape}")


def _bool_vec(T: int, which: str) -> np.ndarray:
    a = np.zeros((T,), dtype=bool)
    if T <= 0:
        return a
    if which == "is_first":
        a[0] = True
    elif which == "is_last":
        a[-1] = True
    elif which == "is_terminal":
        a[:] = False
    else:
        raise ValueError(which)
    return a


def _pad_nan(T: int, D: int) -> np.ndarray:
    return np.full((T, D), np.nan, dtype=np.float32)


def _as_f32(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype == np.float64:
        x = x.astype(np.float32)
    if x.dtype != np.float32:
        x = x.astype(np.float32, copy=False)
    return x


def _as_i64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.dtype != np.int64:
        x = x.astype(np.int64, copy=False)
    return x


def _canonicalize_common(
    *,
    tensors: dict[str, np.ndarray],
    T: int,
    episode_index: int,
    task_index: np.ndarray | None,
    timestamp: np.ndarray | None,
    frame_index: np.ndarray | None,
    index: np.ndarray | None,
) -> dict[str, np.ndarray]:
    if task_index is None:
        task_index = np.zeros((T,), dtype=np.int64)
    if frame_index is None:
        frame_index = np.arange(T, dtype=np.int64)
    if index is None:
        index = np.arange(T, dtype=np.int64)
    if timestamp is None:
        timestamp = frame_index.astype(np.float32)

    tensors["episode_index"] = np.full((T,), int(episode_index), dtype=np.int64)
    tensors["task_index"] = _as_i64(_ensure_1d(task_index))
    tensors["frame_index"] = _as_i64(_ensure_1d(frame_index))
    tensors["index"] = _as_i64(_ensure_1d(index))
    tensors["timestamp"] = _as_f32(_ensure_1d(timestamp))
    return tensors


def _write_aligned_episode(
    *,
    aligned_episode_dir: Path,
    canonical_tensors: dict[str, np.ndarray],
    task: str,
    language_instruction: list[str],
    meta_extra: dict[str, Any],
) -> None:
    aligned_episode_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(aligned_episode_dir / "tensors.npz", **canonical_tensors)
    _write_json(aligned_episode_dir / "task.json", {"task": task})
    _write_json(aligned_episode_dir / "language_instruction.json", language_instruction)

    meta = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "canonical_version": CANONICAL_VERSION,
        "frames": int(next(iter(canonical_tensors.values())).shape[0]) if canonical_tensors else 0,
        "keys": sorted(list(canonical_tensors.keys())),
        **meta_extra,
    }
    _write_json(aligned_episode_dir / "meta.json", meta)


def align_episode_dir_from_rlds(*, rlds_episode_dir: Path, aligned_root: Path) -> Path:
    """
    输入：
      exports/Rlds/episode_000000/
        - tensors.npz   (RLDS key: observation/<name>)
        - meta.json
        - language_instruction.json
    输出：
      exports/aligned/rlds/episode_000000/
        - tensors.npz   (canonical key: observation.images.<name>, observation.state, ...)
        - meta.json / task.json / language_instruction.json
    """
    rlds_episode_dir = Path(rlds_episode_dir)
    aligned_root = Path(aligned_root)

    src_meta = _read_json(rlds_episode_dir / "meta.json")
    ep_idx = int(src_meta.get("episode_index", 0))

    src_npz = np.load(rlds_episode_dir / "tensors.npz", allow_pickle=False)
    action = _as_f32(src_npz["action"])
    T = int(action.shape[0])

    # vectors
    cart = _as_f32(src_npz["observation/cartesian_position"]) if "observation/cartesian_position" in src_npz else _pad_nan(T, 6)
    joint = _as_f32(src_npz["observation/joint_position"]) if "observation/joint_position" in src_npz else _pad_nan(T, 7)
    grip = _as_f32(src_npz["observation/gripper_position"]) if "observation/gripper_position" in src_npz else _pad_nan(T, 1)

    state = np.concatenate([joint, grip], axis=-1).astype(np.float32, copy=False)  # [T,8]

    tensors: dict[str, np.ndarray] = {
        "action": action,
        "observation.cartesian_position": cart,
        "observation.joint_position": joint,
        "observation.gripper_position": grip,
        "observation.state": state,
        "reward": _as_f32(_ensure_1d(src_npz["reward"])) if "reward" in src_npz else np.zeros((T,), dtype=np.float32),
        "discount": _as_f32(_ensure_1d(src_npz["discount"])) if "discount" in src_npz else np.ones((T,), dtype=np.float32),
        "is_first": np.asarray(src_npz["is_first"], dtype=bool) if "is_first" in src_npz else _bool_vec(T, "is_first"),
        "is_last": np.asarray(src_npz["is_last"], dtype=bool) if "is_last" in src_npz else _bool_vec(T, "is_last"),
        "is_terminal": np.asarray(src_npz["is_terminal"], dtype=bool) if "is_terminal" in src_npz else _bool_vec(T, "is_terminal"),
    }

    # images (保持 uint8 HWC)
    img_map = {
        "observation/wrist_image_left": "observation.images.wrist_image_left",
        "observation/exterior_image_1_left": "observation.images.exterior_image_1_left",
        "observation/exterior_image_2_left": "observation.images.exterior_image_2_left",
    }
    for src_k, dst_k in img_map.items():
        if src_k in src_npz:
            tensors[dst_k] = np.asarray(src_npz[src_k])

    tensors = _canonicalize_common(
        tensors=tensors,
        T=T,
        episode_index=ep_idx,
        task_index=None,
        timestamp=None,
        frame_index=None,
        index=None,
    )

    language = _read_json(rlds_episode_dir / "language_instruction.json")
    if not isinstance(language, list):
        language = [str(language)] * T
    language = [str(s) for s in language]
    if len(language) != T:
        # 尽量对齐长度（不抛错，避免因为脏数据中断）
        if len(language) < T:
            language = (language + [""] * T)[:T]
        else:
            language = language[:T]
    task = _first_non_empty(language)

    out_dir = aligned_root / f"episode_{ep_idx:06d}"
    _write_aligned_episode(
        aligned_episode_dir=out_dir,
        canonical_tensors=tensors,
        task=task,
        language_instruction=language,
        meta_extra={
            "source": "rlds",
            "source_episode_dir": str(rlds_episode_dir),
            "source_meta": src_meta,
        },
    )
    return out_dir


def align_episode_dir_from_lerobot(*, lerobot_episode_dir: Path, aligned_root: Path) -> Path:
    """
    输入：
      exports/lerobot/.../episodes/episode_001000/
        - tensors.npz (LeRobot key: observation.state / observation.images.*)
        - meta.json
        - task.json
    输出：
      exports/aligned/lerobot/episode_001000/
        - tensors.npz（canonical）
        - meta.json / task.json / language_instruction.json
    """
    lerobot_episode_dir = Path(lerobot_episode_dir)
    aligned_root = Path(aligned_root)

    src_meta = _read_json(lerobot_episode_dir / "meta.json")
    ep_idx = int(src_meta.get("episode_index", 0))

    src_npz = np.load(lerobot_episode_dir / "tensors.npz", allow_pickle=False)
    action = _as_f32(src_npz["action"])
    T = int(action.shape[0])

    state = _as_f32(src_npz["observation.state"]) if "observation.state" in src_npz else _pad_nan(T, 8)
    if state.ndim != 2 or state.shape[1] != 8:
        raise ValueError(f"expect observation.state shape [T,8], got {state.shape}")
    joint = state[:, :7]
    grip = state[:, 7:8]
    cart = _pad_nan(T, 6)  # LeRobot 侧通常没有 cartesian_position，先填 NaN

    tensors: dict[str, np.ndarray] = {
        "action": action,
        "observation.state": state,
        "observation.joint_position": joint.astype(np.float32, copy=False),
        "observation.gripper_position": grip.astype(np.float32, copy=False),
        "observation.cartesian_position": cart,
        # RLDS 常见字段：LeRobot 源数据缺失 -> 采用可控默认值
        "reward": np.zeros((T,), dtype=np.float32),
        "discount": np.ones((T,), dtype=np.float32),
        "is_first": _bool_vec(T, "is_first"),
        "is_last": _bool_vec(T, "is_last"),
        "is_terminal": _bool_vec(T, "is_terminal"),
    }

    # LeRobot 原生字段
    for k in ["timestamp", "frame_index", "index", "episode_index", "task_index"]:
        if k in src_npz:
            tensors[k] = np.asarray(src_npz[k])

    # images（如果源导出包含）
    for k in [
        "observation.images.wrist_image_left",
        "observation.images.exterior_image_1_left",
        "observation.images.exterior_image_2_left",
    ]:
        if k in src_npz:
            tensors[k] = np.asarray(src_npz[k])

    tensors = _canonicalize_common(
        tensors=tensors,
        T=T,
        episode_index=ep_idx,
        task_index=tensors.get("task_index"),
        timestamp=tensors.get("timestamp"),
        frame_index=tensors.get("frame_index"),
        index=tensors.get("index"),
    )

    task_obj = _read_json(lerobot_episode_dir / "task.json")
    task = str(task_obj.get("task", "")) if isinstance(task_obj, dict) else str(task_obj)
    language = [task] * T

    out_dir = aligned_root / f"episode_{ep_idx:06d}"
    _write_aligned_episode(
        aligned_episode_dir=out_dir,
        canonical_tensors=tensors,
        task=task,
        language_instruction=language,
        meta_extra={
            "source": "lerobot",
            "source_episode_dir": str(lerobot_episode_dir),
            "source_meta": src_meta,
        },
    )
    return out_dir


