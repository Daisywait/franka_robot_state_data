#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from bisect import bisect_left
from collections import deque
from typing import Dict, List, Tuple, Optional, Iterable


def _topic_to_filename(topic: str) -> str:
    if topic.endswith('.csv'):
        return topic
    if topic.startswith('/'):
        name = topic.strip('/').replace('/', '__')
    else:
        name = topic.replace('/', '__')
    return f"{name}.csv"


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _row_time_ns(row: Dict[str, str]) -> Optional[int]:
    sec = _parse_int(row.get("header.stamp.sec"))
    nsec = _parse_int(row.get("header.stamp.nanosec"))
    if sec is not None and nsec is not None:
        return sec * 1_000_000_000 + nsec
    t = _parse_int(row.get("bag_time_ns"))
    return t


def _read_csv(path: str) -> Tuple[List[str], List[int], List[Dict[str, str]]]:
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"Empty CSV header: {path}")
        header = list(reader.fieldnames)
        times: List[int] = []
        rows: List[Dict[str, str]] = []
        for row in reader:
            t = _row_time_ns(row)
            if t is None:
                continue
            times.append(t)
            rows.append(row)
    return header, times, rows


def _nearest_index(times: List[int], t0: int) -> int:
    if not times:
        return -1
    i = bisect_left(times, t0)
    if i == 0:
        return 0
    if i >= len(times):
        return len(times) - 1
    before = times[i - 1]
    after = times[i]
    if abs(after - t0) < abs(t0 - before):
        return i
    return i - 1


def _normalize_frame(name: str) -> str:
    return name.lstrip("/")


def _quat_mul(q1: Tuple[float, float, float, float], q2: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def _quat_conj(q: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    x, y, z, w = q
    return (-x, -y, -z, w)


def _quat_rotate(q: Tuple[float, float, float, float], v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    qx, qy, qz, qw = q
    vx, vy, vz = v
    # v' = v + 2*w*(q_vec x v) + 2*(q_vec x (q_vec x v))
    uvx = qy * vz - qz * vy
    uvy = qz * vx - qx * vz
    uvz = qx * vy - qy * vx

    uuvx = qy * uvz - qz * uvy
    uuvy = qz * uvx - qx * uvz
    uuvz = qx * uvy - qy * uvx

    return (
        vx + 2.0 * (qw * uvx + uuvx),
        vy + 2.0 * (qw * uvy + uuvy),
        vz + 2.0 * (qw * uvz + uuvz),
    )


def _transform_compose(
    a: Tuple[Tuple[float, float, float], Tuple[float, float, float, float]],
    b: Tuple[Tuple[float, float, float], Tuple[float, float, float, float]],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    pa, qa = a
    pb, qb = b
    rb = _quat_rotate(qa, pb)
    pc = (pa[0] + rb[0], pa[1] + rb[1], pa[2] + rb[2])
    qc = _quat_mul(qa, qb)
    return pc, qc


def _transform_inverse(
    t: Tuple[Tuple[float, float, float], Tuple[float, float, float, float]],
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    p, q = t
    qi = _quat_conj(q)
    p_inv = _quat_rotate(qi, (-p[0], -p[1], -p[2]))
    return p_inv, qi


def _identity_transform() -> Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]:
    return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)


def _load_tf_dynamic(tf_path: str) -> Dict[Tuple[str, str], Tuple[List[int], List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]]]:
    edges: Dict[Tuple[str, str], Tuple[List[int], List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]]] = {}
    if not os.path.exists(tf_path):
        return edges
    with open(tf_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return edges
        for row in reader:
            transforms_json = row.get("transforms", "")
            if not transforms_json:
                continue
            try:
                transforms = json.loads(transforms_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(transforms, list):
                continue
            for tr in transforms:
                try:
                    parent = _normalize_frame(tr["header"]["frame_id"])
                    child = _normalize_frame(tr["child_frame_id"])
                    sec = int(tr["header"]["stamp"]["sec"])
                    nsec = int(tr["header"]["stamp"]["nanosec"])
                    t_ns = sec * 1_000_000_000 + nsec
                    trans = tr["transform"]["translation"]
                    rot = tr["transform"]["rotation"]
                    tf = (
                        (float(trans["x"]), float(trans["y"]), float(trans["z"])),
                        (float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])),
                    )
                    times, tfs = edges.setdefault((parent, child), ([], []))
                    times.append(t_ns)
                    tfs.append(tf)
                except Exception:
                    continue
    # Ensure times are sorted
    for key, (times, tfs) in edges.items():
        if any(times[i] > times[i + 1] for i in range(len(times) - 1)):
            pairs = sorted(zip(times, tfs), key=lambda x: x[0])
            edges[key] = ([p[0] for p in pairs], [p[1] for p in pairs])
    return edges


def _load_tf_static(tf_static_path: str) -> Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
    edges: Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]] = {}
    if not os.path.exists(tf_static_path):
        return edges
    with open(tf_static_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return edges
        for row in reader:
            transforms_json = row.get("transforms", "")
            if not transforms_json:
                continue
            try:
                transforms = json.loads(transforms_json)
            except json.JSONDecodeError:
                continue
            if not isinstance(transforms, list):
                continue
            for tr in transforms:
                try:
                    parent = _normalize_frame(tr["header"]["frame_id"])
                    child = _normalize_frame(tr["child_frame_id"])
                    trans = tr["transform"]["translation"]
                    rot = tr["transform"]["rotation"]
                    tf = (
                        (float(trans["x"]), float(trans["y"]), float(trans["z"])),
                        (float(rot["x"]), float(rot["y"]), float(rot["z"]), float(rot["w"])),
                    )
                    edges[(parent, child)] = tf
                except Exception:
                    continue
    return edges


def _build_adj(
    dynamic: Dict[Tuple[str, str], Tuple[List[int], List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]]],
    static: Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]],
) -> Dict[str, List[Tuple[str, Tuple[str, str], int]]]:
    adj: Dict[str, List[Tuple[str, Tuple[str, str], int]]] = {}
    for edge in list(dynamic.keys()) + list(static.keys()):
        parent, child = edge
        adj.setdefault(parent, []).append((child, edge, 1))
        adj.setdefault(child, []).append((parent, edge, -1))
    return adj


def _edge_transform(
    edge: Tuple[str, str],
    t0: int,
    tol_ns: int,
    dynamic: Dict[Tuple[str, str], Tuple[List[int], List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]]],
    static: Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]],
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
    if edge in static:
        return static[edge]
    series = dynamic.get(edge)
    if series is None:
        return None
    times, tfs = series
    idx = _nearest_index(times, t0)
    if idx < 0:
        return None
    if abs(times[idx] - t0) > tol_ns:
        return None
    return tfs[idx]


def _find_transform(
    adj: Dict[str, List[Tuple[str, Tuple[str, str], int]]],
    dynamic: Dict[Tuple[str, str], Tuple[List[int], List[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]]],
    static: Dict[Tuple[str, str], Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]],
    src: str,
    dst: str,
    t0: int,
    tol_ns: int,
) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float, float]]]:
    src_n = _normalize_frame(src)
    dst_n = _normalize_frame(dst)
    if src_n == dst_n:
        return _identity_transform()
    if src_n not in adj or dst_n not in adj:
        return None
    visited = set([src_n])
    queue = deque([(src_n, _identity_transform())])
    while queue:
        frame, tf_src_frame = queue.popleft()
        for neighbor, edge, direction in adj.get(frame, []):
            if neighbor in visited:
                continue
            tf_edge = _edge_transform(edge, t0, tol_ns, dynamic, static)
            if tf_edge is None:
                continue
            if direction < 0:
                tf_edge = _transform_inverse(tf_edge)
            tf_src_neighbor = _transform_compose(tf_src_frame, tf_edge)
            if neighbor == dst_n:
                return tf_src_neighbor
            visited.add(neighbor)
            queue.append((neighbor, tf_src_neighbor))
    return None


def align_csv(
    csv_dir: str,
    base_topic: str,
    out_path: str,
    tolerance_ms: float,
    topics: List[str] = None,
    drop_unmatched: bool = True,
    ee_parent: str = "fr3_link0",
    ee_child: str = "robotiq_85_base_link",
    gripper_parent: str = "robotiq_85_base_link",
    left_tip: str = "robotiq_85_left_finger_tip_link",
    right_tip: str = "robotiq_85_right_finger_tip_link",
) -> None:
    if not os.path.isdir(csv_dir):
        raise SystemExit(f"CSV dir not found: {csv_dir}")

    base_file = _topic_to_filename(base_topic)
    base_path = base_file if os.path.isabs(base_file) else os.path.join(csv_dir, base_file)
    if not os.path.exists(base_path):
        raise SystemExit(f"Base CSV not found: {base_path}")

    tol_ns = int(tolerance_ms * 1e6)

    base_header, base_times, base_rows = _read_csv(base_path)
    if not base_rows:
        raise SystemExit(f"Base CSV has no rows: {base_path}")

    # Collect other topics
    if topics is None or len(topics) == 0:
        candidates = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
        topics = [os.path.join(csv_dir, f) for f in candidates]

    other_infos = []
    tf_path = os.path.join(csv_dir, "tf.csv")
    tf_static_path = os.path.join(csv_dir, "tf_static.csv")
    for t in topics:
        if t == base_topic:
            continue
        t_file = _topic_to_filename(t)
        t_path = t_file if os.path.isabs(t_file) else os.path.join(csv_dir, t_file)
        if os.path.abspath(t_path) == os.path.abspath(base_path):
            continue
        if os.path.basename(t_path) in ("tf.csv", "tf_static.csv"):
            continue
        if not os.path.exists(t_path):
            sys.stderr.write(f"[WARN] Missing CSV, skip: {t_path}\n")
            continue
        header, times, rows = _read_csv(t_path)
        prefix = os.path.splitext(os.path.basename(t_path))[0]
        other_infos.append((prefix, header, times, rows))

    # TF graph (dynamic + static)
    tf_dynamic = _load_tf_dynamic(tf_path)
    tf_static = _load_tf_static(tf_static_path)
    tf_adj = _build_adj(tf_dynamic, tf_static)

    # Build output header
    out_header = list(base_header)
    for prefix, header, _, _ in other_infos:
        for col in header:
            out_header.append(f"{prefix}.{col}")
    out_header.extend(
        [
            "ee_pose.position.x",
            "ee_pose.position.y",
            "ee_pose.position.z",
            "ee_pose.orientation.x",
            "ee_pose.orientation.y",
            "ee_pose.orientation.z",
            "ee_pose.orientation.w",
            "gripper_width",
        ]
    )

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=out_header)
        writer.writeheader()

        for base_row in base_rows:
            t0 = _row_time_ns(base_row)
            if t0 is None:
                continue
            out_row = {k: base_row.get(k, '') for k in base_header}
            missing_any = False

            for prefix, header, times, rows in other_infos:
                if not times:
                    missing_any = True
                    for col in header:
                        out_row[f"{prefix}.{col}"] = ''
                    continue

                idx = _nearest_index(times, t0)
                if idx < 0:
                    missing_any = True
                    for col in header:
                        out_row[f"{prefix}.{col}"] = ''
                    continue

                dt = abs(times[idx] - t0)
                if dt > tol_ns:
                    missing_any = True
                    for col in header:
                        out_row[f"{prefix}.{col}"] = ''
                    continue

                row = rows[idx]
                for col in header:
                    out_row[f"{prefix}.{col}"] = row.get(col, '')

            # EE pose from TF
            ee_tf = _find_transform(tf_adj, tf_dynamic, tf_static, ee_parent, ee_child, t0, tol_ns)
            if ee_tf is None:
                missing_any = True
                for col in (
                    "ee_pose.position.x",
                    "ee_pose.position.y",
                    "ee_pose.position.z",
                    "ee_pose.orientation.x",
                    "ee_pose.orientation.y",
                    "ee_pose.orientation.z",
                    "ee_pose.orientation.w",
                ):
                    out_row[col] = ""
            else:
                p, q = ee_tf
                out_row["ee_pose.position.x"] = p[0]
                out_row["ee_pose.position.y"] = p[1]
                out_row["ee_pose.position.z"] = p[2]
                out_row["ee_pose.orientation.x"] = q[0]
                out_row["ee_pose.orientation.y"] = q[1]
                out_row["ee_pose.orientation.z"] = q[2]
                out_row["ee_pose.orientation.w"] = q[3]

            # Gripper width from TF left/right tips
            left_tf = _find_transform(tf_adj, tf_dynamic, tf_static, gripper_parent, left_tip, t0, tol_ns)
            right_tf = _find_transform(tf_adj, tf_dynamic, tf_static, gripper_parent, right_tip, t0, tol_ns)
            if left_tf is None or right_tf is None:
                missing_any = True
                out_row["gripper_width"] = ""
            else:
                (lp, _), (rp, _) = left_tf, right_tf
                lx, ly, lz = lp
                rx, ry, rz = rp
                dx = float(lx) - float(rx)
                dy = float(ly) - float(ry)
                dz = float(lz) - float(rz)
                out_row["gripper_width"] = (dx * dx + dy * dy + dz * dz) ** 0.5

            if drop_unmatched and missing_any:
                continue

            writer.writerow(out_row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Align per-topic CSVs into a single wide CSV.")
    ap.add_argument("--csv_dir", required=True, help="Directory containing per-topic CSV files")
    ap.add_argument(
        "--base_topic",
        default="/franka_robot_state_broadcaster/robot_state",
        help="Base topic (ROS topic or CSV filename)",
    )
    ap.add_argument(
        "--tolerance_ms",
        type=float,
        default=5.0,
        help="Max time difference for alignment (ms)",
    )
    ap.add_argument(
        "--out",
        default="./aligned.csv",
        help="Output aligned CSV path",
    )
    ap.add_argument(
        "--topics",
        nargs="+",
        default=None,
        help="Optional list of topics/CSV files to include (default: all CSV in dir)",
    )
    ap.add_argument(
        "--drop_unmatched",
        action="store_true",
        default=True,
        help="Drop rows where any topic has no match within tolerance (default: on)",
    )
    ap.add_argument(
        "--keep_unmatched",
        action="store_true",
        help="Keep rows even if some topics have no match",
    )
    ap.add_argument(
        "--ee_parent",
        default="fr3_link0",
        help="TF parent frame for EE pose",
    )
    ap.add_argument(
        "--ee_child",
        default="robotiq_85_base_link",
        help="TF child frame for EE pose",
    )
    ap.add_argument(
        "--gripper_parent",
        default="robotiq_85_base_link",
        help="TF parent frame for gripper tips",
    )
    ap.add_argument(
        "--left_tip",
        default="robotiq_85_left_finger_tip_link",
        help="TF child frame for left tip",
    )
    ap.add_argument(
        "--right_tip",
        default="robotiq_85_right_finger_tip_link",
        help="TF child frame for right tip",
    )
    args = ap.parse_args()

    align_csv(
        csv_dir=os.path.abspath(os.path.expanduser(args.csv_dir)),
        base_topic=args.base_topic,
        out_path=os.path.abspath(os.path.expanduser(args.out)),
        tolerance_ms=args.tolerance_ms,
        topics=args.topics,
        drop_unmatched=(args.drop_unmatched and not args.keep_unmatched),
        ee_parent=args.ee_parent,
        ee_child=args.ee_child,
        gripper_parent=args.gripper_parent,
        left_tip=args.left_tip,
        right_tip=args.right_tip,
    )


if __name__ == "__main__":
    main()
