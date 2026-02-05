#!/usr/bin/env python3
import argparse
import array
import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

TOPICS = [                       
    "/franka_robot_state_broadcaster/robot_state",            # fr3 full state / 机械臂全状态
    "/joint_states",                                          # general + gripper joints / 关节状态（含夹爪）
    "/franka_robot_state_broadcaster/current_pose",           # ee pose (easy) / 末端位姿（直接话题）
    "/franka_robot_state_broadcaster/external_wrench_in_base_frame",  # external wrench in base frame / 末端外力/力矩（基坐标系）
    "/franka_robot_state_broadcaster/external_joint_torques", # external joint torques (contact proxy) / 关节外力矩估计（接触代理）
    "/tf", "/tf_static",                                      # frames / 坐标系变换
]

def _ros2_import_or_die():
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except Exception as exc:
        sys.stderr.write(
            "\nERROR: ROS2 python libraries not available.\n"
            "Make sure you are in a ROS2 environment and can import: "
            "rosbag2_py, rclpy, rosidl_runtime_py.\n"
            f"Import error: {exc}\n"
        )
        raise
    return rosbag2_py, deserialize_message, get_message

def run_cmd(cmd, check=True):
    return subprocess.run(cmd, check=check, text=True, capture_output=True)

def _expand_path(path):
    return os.path.abspath(os.path.expanduser(path))

def _unique_path(path):
    if not os.path.exists(path):
        return path
    base = path
    i = 1
    while True:
        candidate = f"{base}_{i}"
        if not os.path.exists(candidate):
            return candidate
        i += 1

def _is_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, bool, str)) or value is None

def _flatten_dict(
    data: Dict[str, Any],
    prefix: str = "",
    expand_arrays: bool = True,
    array_lengths: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}{key}" if prefix == "" else f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(_flatten_dict(value, full_key, expand_arrays, array_lengths))
        elif isinstance(value, (list, tuple)):
            if expand_arrays and all(_is_scalar(v) for v in value):
                if array_lengths is not None:
                    if full_key not in array_lengths:
                        array_lengths[full_key] = len(value)
                    length = array_lengths[full_key]
                else:
                    length = len(value)
                padded = list(value[:length]) + [None] * max(0, length - len(value))
                for i in range(length):
                    flat[f"{full_key}[{i}]"] = padded[i]
            else:
                flat[full_key] = json.dumps(value, ensure_ascii=True)
        else:
            flat[full_key] = value
    return flat

def _msg_value_to_python(value: Any) -> Any:
    if hasattr(value, "get_fields_and_field_types") or hasattr(value, "_fields_and_field_types"):
        return _message_to_dict(value)
    if isinstance(value, (list, tuple)):
        return [_msg_value_to_python(v) for v in value]
    if isinstance(value, array.array):
        return list(value)
    if isinstance(value, (bytes, bytearray)):
        return list(value)
    return value

def _message_to_dict(msg: Any) -> Dict[str, Any]:
    if hasattr(msg, "get_fields_and_field_types"):
        fields = msg.get_fields_and_field_types().keys()
    elif hasattr(msg, "_fields_and_field_types"):
        fields = msg._fields_and_field_types.keys()
    else:
        return {"_value": _msg_value_to_python(msg)}
    out: Dict[str, Any] = {}
    for name in fields:
        out[name] = _msg_value_to_python(getattr(msg, name))
    return out

class _TopicWriter:
    def __init__(self, out_dir: str, topic: str, expand_arrays: bool = True):
        safe_name = topic.strip("/").replace("/", "__")
        self.path = os.path.join(out_dir, f"{safe_name}.csv")
        self.file = open(self.path, "w", newline="")
        self.writer: Optional[csv.DictWriter] = None
        self.columns: List[str] = []
        self.expand_arrays = expand_arrays
        self.array_lengths: Dict[str, int] = {}

    def write(self, row: Dict[str, Any]) -> None:
        if self.writer is None:
            self.columns = list(row.keys())
            self.writer = csv.DictWriter(self.file, fieldnames=self.columns)
            self.writer.writeheader()
        self.writer.writerow({k: row.get(k, None) for k in self.columns})

    def close(self) -> None:
        self.file.close()

def _get_topics_and_types(reader) -> Dict[str, str]:
    mapping = {}
    for t in reader.get_all_topics_and_types():
        mapping[t.name] = t.type
    return mapping

def export_bag(
    bag_dir: str,
    out_dir: str,
    topics: Optional[List[str]] = None,
    expand_arrays: bool = True,
    storage_id: str = "mcap",
) -> None:
    rosbag2_py, deserialize_message, get_message = _ros2_import_or_die()

    if not os.path.isdir(bag_dir):
        raise SystemExit(f"Bag path is not a directory: {bag_dir}")
    os.makedirs(out_dir, exist_ok=True)

    storage_options = rosbag2_py.StorageOptions(uri=bag_dir, storage_id=storage_id)
    converter_options = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )

    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_type_map = _get_topics_and_types(reader)
    if not topic_type_map:
        raise SystemExit("No topics found in bag.")

    selected = topics or sorted(topic_type_map.keys())
    missing = [t for t in selected if t not in topic_type_map]
    if missing:
        raise SystemExit(f"Requested topics not found: {missing}")

    writers: Dict[str, _TopicWriter] = {
        t: _TopicWriter(out_dir, t, expand_arrays=expand_arrays) for t in selected
    }

    try:
        while reader.has_next():
            (topic, data, t) = reader.read_next()
            if topic not in writers:
                continue
            msg_type = get_message(topic_type_map[topic])
            msg = deserialize_message(data, msg_type)
            msg_dict = _message_to_dict(msg)

            row = {"bag_time_ns": t}
            flat = _flatten_dict(
                msg_dict,
                prefix="",
                expand_arrays=expand_arrays,
                array_lengths=writers[topic].array_lengths,
            )
            row.update(flat)
            writers[topic].write(row)
    finally:
        for w in writers.values():
            w.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/franka_robot_state/data", help="dataset root folder")
    ap.add_argument("--task_id", default="", help="optional task id for grouping")
    ap.add_argument("--run_id", default="", help="optional run id (default: timestamp)")
    ap.add_argument("--operator", default="unknown")
    ap.add_argument("--notes", default="")
    ap.add_argument("--ee_frame", default="robotiq_85_base_link")
    ap.add_argument("--base_frame", default="fr3_link0")
    ap.add_argument("--bag_storage", default="mcap", choices=["mcap", "sqlite3"])
    ap.add_argument("--allow_missing_topics", action="store_true", help="do not fail if some topics are missing")
    ap.add_argument("--duration", type=float, default=0.0, help="record duration in seconds (0 = until Ctrl+C)")
    ap.add_argument("--export_csv", action="store_true", help="export per-topic CSV after recording")
    ap.add_argument("--csv_dir", default="", help="optional CSV output dir (default: <session_dir>/csv)")
    ap.add_argument(
        "--csv_no_expand_arrays",
        action="store_true",
        help="do not expand numeric arrays into columns in CSV",
    )
    args = ap.parse_args()

    # Resolve paths
    root_dir = _expand_path(args.root)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.task_id:
        session_dir = os.path.join(root_dir, f"task_{args.task_id}", f"run_{run_id}")
    else:
        session_dir = os.path.join(root_dir, f"run_{run_id}")
    session_dir = _unique_path(session_dir)
    os.makedirs(session_dir, exist_ok=True)

    # Check ros2 availability
    try:
        run_cmd(["ros2", "--help"])
    except Exception as exc:
        raise SystemExit(f"ros2 not available: {exc}")

    # Check topics exist
    topic_check_failed = False
    try:
        topics_out = run_cmd(["ros2", "topic", "list"]).stdout.splitlines()
        missing = [t for t in TOPICS if t not in topics_out]
    except Exception:
        topic_check_failed = True
        missing = []
    if missing and not args.allow_missing_topics:
        raise SystemExit(f"Missing topics (use --allow_missing_topics to override): {missing}")
    if missing and args.allow_missing_topics:
        print(f"Warning: missing topics, continuing anyway: {missing}")
    if topic_check_failed:
        print("Warning: failed to list topics; continuing without validation.")

    # Output paths
    bag_path = _unique_path(os.path.join(session_dir, "bag"))
    log_path = os.path.join(session_dir, "rosbag.log")

    # Write metadata
    meta = {
        "task_id": args.task_id,
        "run_id": run_id,
        "operator": args.operator,
        "notes": args.notes,
        "script_start_unix": time.time(),
        "script_start_local": datetime.now().isoformat(timespec="seconds"),
        "topics": TOPICS,
        "bag_storage": args.bag_storage,
        "duration_requested_sec": args.duration,
        "missing_topics": missing,
        "topic_check_failed": topic_check_failed,
        "paths": {
            "root_dir": root_dir,
            "session_dir": session_dir,
            "bag_dir": bag_path,
            "rosbag_log": log_path
        },
        "frames": {
            "base_frame": args.base_frame,
            "ee_frame": args.ee_frame
        },
        "tactile": {
            "wrench_topic": "/franka_robot_state_broadcaster/external_wrench_in_base_frame",
            "joint_torque_topic": "/franka_robot_state_broadcaster/external_joint_torques",
            "wrench_frame_expected": args.base_frame
        },
        "tf_hint": {
            "left_tip": "robotiq_85_left_finger_tip_link",
            "right_tip": "robotiq_85_right_finger_tip_link"
        }
    }

    meta_path = os.path.join(session_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Start rosbag
    cmd = ["ros2", "bag", "record", "-o", bag_path, "--storage", args.bag_storage] + TOPICS
    print("Starting rosbag:\n  " + " ".join(cmd))
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=logf)

        time.sleep(1.0)
        if proc.poll() is not None:
            meta["recording_status"] = "failed_to_start"
            meta["exit_code"] = proc.returncode
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            raise SystemExit(f"rosbag exited early (code={proc.returncode}). See log: {log_path}")

        meta["record_start_unix"] = time.time()
        meta["record_start_local"] = datetime.now().isoformat(timespec="seconds")
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        print("\nRecording... Press Ctrl+C to stop.\n")
        interrupted = False
        timed_out = False
        try:
            if args.duration and args.duration > 0:
                try:
                    proc.wait(timeout=args.duration)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    print("\nDuration reached. Stopping rosbag...")
                    if proc.poll() is None:
                        proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            else:
                proc.wait()
        except KeyboardInterrupt:
            interrupted = True
            print("\nStopping rosbag...")
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Update end time
    meta["record_end_unix"] = time.time()
    meta["record_end_local"] = datetime.now().isoformat(timespec="seconds")
    if "record_start_unix" in meta:
        meta["record_duration_sec"] = max(0.0, meta["record_end_unix"] - meta["record_start_unix"])
    meta["exit_code"] = proc.returncode
    if interrupted:
        meta["recording_status"] = "interrupted"
    elif timed_out:
        meta["recording_status"] = "duration_elapsed"
    elif proc.returncode == 0:
        meta["recording_status"] = "completed"
    else:
        meta["recording_status"] = "error"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Optional CSV export
    if args.export_csv:
        csv_dir = args.csv_dir or os.path.join(session_dir, "csv")
        meta.setdefault("exports", {})
        meta["exports"]["csv_dir"] = csv_dir
        meta["exports"]["csv_expand_arrays"] = not args.csv_no_expand_arrays
        try:
            export_bag(
                bag_dir=bag_path,
                out_dir=csv_dir,
                topics=TOPICS,
                expand_arrays=not args.csv_no_expand_arrays,
                storage_id=args.bag_storage,
            )
            meta["exports"]["csv_status"] = "completed"
        except Exception as exc:
            meta["exports"]["csv_status"] = "error"
            meta["exports"]["csv_error"] = str(exc)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    print(f"Saved:\n  {bag_path}\n  {meta_path}\n  {log_path}")

if __name__ == "__main__":
    main()
