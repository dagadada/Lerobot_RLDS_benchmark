"""
Compare DROID RLDS (TFDS) episodes 0..N-1 with the local LeRobot-parquet dataset.

This script is intended for sanity-checking whether LeRobot episode ordering/content
matches the RLDS/TFDS DROID dataset.

Run (recommended):
  /home/haiz/Software/anaconda3/envs/rlds_env/bin/python RldsAndLerobot/compare_rlds_lerobot_ep0_39.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pyarrow.parquet as pq
import tensorflow as tf
import tensorflow_datasets as tfds


def _wait_until_ready(builder_dir: Path, *, poll_s: float = 30.0) -> None:
    """Wait until the TFDS directory has no partial gsutil temp files."""
    while True:
        gstmp = list(builder_dir.glob("*.gstmp")) + list(builder_dir.glob("*_.gstmp"))
        if not gstmp:
            return
        print(f"[WAIT] {len(gstmp)} .gstmp files still present (downloading). sleeping {poll_s:.0f}s ...")
        time.sleep(poll_s)


def _load_lerobot_episode(
    lerobot_root: Path, episode_index: int
) -> Dict[str, np.ndarray]:
    chunk = episode_index // 1000
    p = (
        lerobot_root
        / "data"
        / f"chunk-{chunk:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )
    if not p.exists():
        raise FileNotFoundError(f"Missing LeRobot parquet: {p}")
    table = pq.read_table(
        p,
        columns=[
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        ],
    )
    out: Dict[str, np.ndarray] = {}
    for name in table.column_names:
        out[name] = table[name].to_numpy(zero_copy_only=False)
    return out


def _count_steps(steps_ds: tf.data.Dataset) -> int:
    card = tf.data.experimental.cardinality(steps_ds)
    try:
        c = int(card.numpy())
    except Exception:
        c = -1
    if c >= 0:
        return c
    # Fallback: reduce
    n = steps_ds.reduce(tf.constant(0, dtype=tf.int64), lambda x, _: x + 1)
    return int(n.numpy())


def _extract_step_arrays(
    steps_ds: tf.data.Dataset,
    *,
    k: int,
    obs_state_path: Tuple[str, ...],
    action_key: str,
    timestamp_key: str | None,
) -> Dict[str, np.ndarray]:
    """Take first k steps and return numpy arrays for selected keys."""
    states = []
    actions = []
    timestamps = []

    for step in steps_ds.take(k):
        # state
        cur: Any = step
        for p in obs_state_path:
            cur = cur[p]
        states.append(cur.numpy())
        # action
        actions.append(step[action_key].numpy())
        # timestamp (optional)
        if timestamp_key is not None:
            timestamps.append(step[timestamp_key].numpy())

    out = {
        "state": np.asarray(states),
        "action": np.asarray(actions),
    }
    if timestamp_key is not None:
        out["timestamp"] = np.asarray(timestamps).reshape(-1)
    return out


def _pick_keys_from_first_step(step: Dict[str, Any]) -> Tuple[Tuple[str, ...], str, str | None]:
    # action key
    if "action" not in step:
        raise KeyError(f"RLDS step has no `action` key. keys={list(step.keys())}")
    action_key = "action"

    # observation.state path
    if "observation" in step and isinstance(step["observation"], dict):
        if "state" in step["observation"]:
            obs_state_path = ("observation", "state")
        elif "proprio" in step["observation"]:
            # fallback (some datasets use proprio)
            obs_state_path = ("observation", "proprio")
        else:
            raise KeyError(
                f"RLDS step observation has no `state`/`proprio`. obs_keys={list(step['observation'].keys())}"
            )
    else:
        raise KeyError("RLDS step has no `observation` dict")

    # timestamp key (optional)
    timestamp_key = "timestamp" if "timestamp" in step else None
    return obs_state_path, action_key, timestamp_key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rlds_builder_dir",
        type=str,
        default="/home/haiz/Projects/VLA/data/droid_rlds_raw_subset/droid/1.0.0",
    )
    ap.add_argument(
        "--lerobot_root",
        type=str,
        default="/home/haiz/Projects/VLA/data/droid_lerobot",
    )
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--compare_steps", type=int, default=3, help="Compare first K steps of state/action/timestamp.")
    ap.add_argument("--atol", type=float, default=1e-6)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--wait", action="store_true", help="Wait for download to finish (no .gstmp in builder dir).")
    args = ap.parse_args()

    builder_dir = Path(args.rlds_builder_dir)
    lerobot_root = Path(args.lerobot_root)

    if args.wait:
        _wait_until_ready(builder_dir)

    builder = tfds.builder_from_directory(str(builder_dir))
    split = f"train[0:{args.episodes}]"
    ds = builder.as_dataset(split=split)

    # Use first episode/first step to decide key mapping.
    first_ep = next(iter(ds.take(1)))
    first_step = next(iter(first_ep["steps"].take(1)))
    # Convert to python dict for key inspection.
    first_step_np = tf.nest.map_structure(lambda x: x, first_step)
    obs_state_path, action_key, timestamp_key = _pick_keys_from_first_step(first_step_np)

    print("[INFO] RLDS keys mapping:")
    print("  obs_state_path:", ".".join(obs_state_path))
    print("  action_key:", action_key)
    print("  timestamp_key:", timestamp_key)

    mismatches = []
    for ep_idx, ep in enumerate(ds):
        ep_idx = int(ep_idx)
        steps_ds = ep["steps"]
        rlds_len = _count_steps(steps_ds)
        lerobot = _load_lerobot_episode(lerobot_root, ep_idx)
        lerobot_len = int(lerobot["episode_index"].shape[0])

        ok_len = (rlds_len == lerobot_len)

        # Compare first few steps numerically.
        k = min(int(args.compare_steps), rlds_len, lerobot_len)
        rlds_k = _extract_step_arrays(
            steps_ds,
            k=k,
            obs_state_path=obs_state_path,
            action_key=action_key,
            timestamp_key=timestamp_key,
        )
        lerobot_state_k = np.asarray(lerobot["observation.state"][:k])
        lerobot_action_k = np.asarray(lerobot["action"][:k])
        ok_state = np.allclose(rlds_k["state"], lerobot_state_k, rtol=args.rtol, atol=args.atol)
        ok_action = np.allclose(rlds_k["action"], lerobot_action_k, rtol=args.rtol, atol=args.atol)

        ok_ts = True
        if timestamp_key is not None:
            lerobot_ts_k = np.asarray(lerobot["timestamp"][:k]).reshape(-1)
            ok_ts = np.allclose(rlds_k["timestamp"], lerobot_ts_k, rtol=args.rtol, atol=args.atol)

        if not (ok_len and ok_state and ok_action and ok_ts):
            mismatches.append(
                {
                    "episode": ep_idx,
                    "rlds_len": rlds_len,
                    "lerobot_len": lerobot_len,
                    "ok_len": ok_len,
                    "ok_state": ok_state,
                    "ok_action": ok_action,
                    "ok_timestamp": ok_ts,
                }
            )

        print(
            f"[EP {ep_idx:03d}] len(rlds)={rlds_len} len(lerobot)={lerobot_len} "
            f"state={ok_state} action={ok_action} ts={ok_ts}"
        )

    out = {
        "episodes": int(args.episodes),
        "compare_steps": int(args.compare_steps),
        "rtol": float(args.rtol),
        "atol": float(args.atol),
        "mismatches": mismatches,
    }
    print("[SUMMARY] mismatches:", len(mismatches))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()






