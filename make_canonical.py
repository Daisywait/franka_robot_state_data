#!/usr/bin/env python3
import argparse
import csv
import math
import os
import sys
from typing import Dict, List, Optional, Tuple, Union

Number = Union[int, float]
Row = Dict[str, Optional[Number]]


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _row_time_ns(row: Dict[str, str]) -> Optional[int]:
    sec = _parse_int(row.get("header.stamp.sec"))
    nsec = _parse_int(row.get("header.stamp.nanosec"))
    if sec is not None and nsec is not None:
        return sec * 1_000_000_000 + nsec
    return _parse_int(row.get("bag_time_ns"))


def _pick_twist_prefix(fields: List[str]) -> Optional[str]:
    for prefix in ("b_dp_ee_c", "o_dp_ee_c"):
        if f"{prefix}.twist.linear.x" in fields:
            return prefix
    return None


def _median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2 == 1:
        return values[mid]
    return 0.5 * (values[mid - 1] + values[mid])


def _mad(values: List[float], median: float) -> Optional[float]:
    if not values:
        return None
    dev = [abs(v - median) for v in values]
    return _median(dev)


def _format_value(value: Optional[float]) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return repr(value)
    return str(value)


def _compute_baseline_window(
    rows: List[Row],
    duration_ns: int,
    min_stationary_frac: float,
) -> Optional[Tuple[int, int]]:
    if not rows:
        return None
    best: Optional[Tuple[int, int, float]] = None
    i = 0
    sum_force = 0.0
    count_force = 0
    stationary_count = 0

    for j, row in enumerate(rows):
        t_j = row["t_ns"]
        if t_j is None:
            continue
        f_j = row.get("force_norm")
        if f_j is not None:
            sum_force += f_j
            count_force += 1
        if row.get("stationary"):
            stationary_count += 1

        while i < j:
            t_i = rows[i]["t_ns"]
            if t_i is None or t_j - t_i <= duration_ns:
                break
            f_i = rows[i].get("force_norm")
            if f_i is not None:
                sum_force -= f_i
                count_force -= 1
            if rows[i].get("stationary"):
                stationary_count -= 1
            i += 1

        t_i = rows[i]["t_ns"]
        if t_i is None or t_j - t_i < duration_ns:
            continue

        window_len = j - i + 1
        if window_len <= 0 or count_force == 0:
            continue

        stationary_frac = stationary_count / window_len
        if stationary_frac < min_stationary_frac:
            continue

        mean_force = sum_force / count_force
        if best is None or mean_force < best[2]:
            best = (i, j, mean_force)

    if best is not None:
        return best[0], best[1]

    # Fallback: pick lowest mean force window regardless of stationary fraction
    best = None
    i = 0
    sum_force = 0.0
    count_force = 0
    for j, row in enumerate(rows):
        t_j = row["t_ns"]
        if t_j is None:
            continue
        f_j = row.get("force_norm")
        if f_j is not None:
            sum_force += f_j
            count_force += 1
        while i < j:
            t_i = rows[i]["t_ns"]
            if t_i is None or t_j - t_i <= duration_ns:
                break
            f_i = rows[i].get("force_norm")
            if f_i is not None:
                sum_force -= f_i
                count_force -= 1
            i += 1
        t_i = rows[i]["t_ns"]
        if t_i is None or t_j - t_i < duration_ns or count_force == 0:
            continue
        mean_force = sum_force / count_force
        if best is None or mean_force < best[2]:
            best = (i, j, mean_force)

    if best is None:
        return None
    return best[0], best[1]


def make_canonical(
    input_path: str,
    output_path: str,
    baseline_seconds: float,
    baseline_start_ns: Optional[int],
    baseline_start_s: Optional[float],
    min_stationary_frac: float,
    ee_speed_thresh: float,
    ee_omega_thresh: float,
    joint_speed_thresh: float,
    gripper_speed_thresh: float,
    contact_k: float,
    contact_thresh: Optional[float],
    include_tau_ext_raw: bool,
) -> None:
    with open(input_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"Empty CSV header: {input_path}")
        fields = list(reader.fieldnames)

        twist_prefix = _pick_twist_prefix(fields)
        if twist_prefix is None:
            sys.stderr.write("[WARN] No ee twist field found (b_dp_ee_c or o_dp_ee_c).\n")
        else:
            sys.stderr.write(f"[INFO] Using ee twist from '{twist_prefix}'.\n")

        wrench_prefix = "franka_robot_state_broadcaster__external_wrench_in_base_frame.wrench"
        wrench_fx = f"{wrench_prefix}.force.x"
        wrench_fy = f"{wrench_prefix}.force.y"
        wrench_fz = f"{wrench_prefix}.force.z"
        wrench_tx = f"{wrench_prefix}.torque.x"
        wrench_ty = f"{wrench_prefix}.torque.y"
        wrench_tz = f"{wrench_prefix}.torque.z"

        rows: List[Row] = []
        prev_width = None
        prev_t_ns = None

        for row in reader:
            t_ns = _row_time_ns(row)
            if t_ns is None:
                continue

            data: Row = {"t_ns": t_ns}

            # EE pose
            data["ee_pos_x"] = _parse_float(row.get("ee_pose.position.x"))
            data["ee_pos_y"] = _parse_float(row.get("ee_pose.position.y"))
            data["ee_pos_z"] = _parse_float(row.get("ee_pose.position.z"))
            data["ee_quat_x"] = _parse_float(row.get("ee_pose.orientation.x"))
            data["ee_quat_y"] = _parse_float(row.get("ee_pose.orientation.y"))
            data["ee_quat_z"] = _parse_float(row.get("ee_pose.orientation.z"))
            data["ee_quat_w"] = _parse_float(row.get("ee_pose.orientation.w"))

            # EE twist
            if twist_prefix:
                data["ee_vel_x"] = _parse_float(row.get(f"{twist_prefix}.twist.linear.x"))
                data["ee_vel_y"] = _parse_float(row.get(f"{twist_prefix}.twist.linear.y"))
                data["ee_vel_z"] = _parse_float(row.get(f"{twist_prefix}.twist.linear.z"))
                data["ee_omega_x"] = _parse_float(row.get(f"{twist_prefix}.twist.angular.x"))
                data["ee_omega_y"] = _parse_float(row.get(f"{twist_prefix}.twist.angular.y"))
                data["ee_omega_z"] = _parse_float(row.get(f"{twist_prefix}.twist.angular.z"))
            else:
                data["ee_vel_x"] = None
                data["ee_vel_y"] = None
                data["ee_vel_z"] = None
                data["ee_omega_x"] = None
                data["ee_omega_y"] = None
                data["ee_omega_z"] = None

            # Wrench
            data["wrench_fx"] = _parse_float(row.get(wrench_fx))
            data["wrench_fy"] = _parse_float(row.get(wrench_fy))
            data["wrench_fz"] = _parse_float(row.get(wrench_fz))
            data["wrench_tx"] = _parse_float(row.get(wrench_tx))
            data["wrench_ty"] = _parse_float(row.get(wrench_ty))
            data["wrench_tz"] = _parse_float(row.get(wrench_tz))

            # Joint state
            for i in range(7):
                data[f"q{i+1}"] = _parse_float(row.get(f"measured_joint_state.position[{i}]"))
                data[f"dq{i+1}"] = _parse_float(row.get(f"measured_joint_state.velocity[{i}]"))
                data[f"tau_ext{i+1}"] = _parse_float(row.get(f"tau_ext_hat_filtered.effort[{i}]"))
                if include_tau_ext_raw:
                    data[f"tau_ext_raw{i+1}"] = _parse_float(
                        row.get(f"franka_robot_state_broadcaster__external_joint_torques.effort[{i}]")
                    )

            # Gripper
            width = _parse_float(row.get("gripper_width"))
            data["gripper_width"] = width
            gripper_speed = None
            if width is not None and prev_width is not None and prev_t_ns is not None:
                dt = (t_ns - prev_t_ns) / 1e9
                if dt > 0:
                    gripper_speed = (width - prev_width) / dt
            data["gripper_speed"] = gripper_speed
            data["gripper_is_moving"] = (
                abs(gripper_speed) > gripper_speed_thresh if gripper_speed is not None else None
            )
            prev_width = width if width is not None else prev_width
            prev_t_ns = t_ns

            # Force norm
            fx = data["wrench_fx"]
            fy = data["wrench_fy"]
            fz = data["wrench_fz"]
            if fx is not None and fy is not None and fz is not None:
                data["force_norm"] = math.sqrt(fx * fx + fy * fy + fz * fz)
            else:
                data["force_norm"] = None

            # Stationary detection
            ee_v = None
            ee_w = None
            if data["ee_vel_x"] is not None and data["ee_vel_y"] is not None and data["ee_vel_z"] is not None:
                ee_v = math.sqrt(
                    data["ee_vel_x"] ** 2 + data["ee_vel_y"] ** 2 + data["ee_vel_z"] ** 2
                )
            if data["ee_omega_x"] is not None and data["ee_omega_y"] is not None and data["ee_omega_z"] is not None:
                ee_w = math.sqrt(
                    data["ee_omega_x"] ** 2 + data["ee_omega_y"] ** 2 + data["ee_omega_z"] ** 2
                )

            stationary = None
            if ee_v is not None and ee_w is not None:
                stationary = ee_v < ee_speed_thresh and ee_w < ee_omega_thresh
            else:
                dq_vals = [data.get(f"dq{i+1}") for i in range(7)]
                if all(v is not None for v in dq_vals):
                    dq_norm = math.sqrt(sum(v * v for v in dq_vals))  # type: ignore[arg-type]
                    stationary = dq_norm < joint_speed_thresh
            data["stationary"] = bool(stationary) if stationary is not None else False

            # Robot mode
            data["robot_mode"] = _parse_float(row.get("robot_mode"))

            rows.append(data)

    if not rows:
        raise SystemExit("No valid rows found.")

    duration_ns = int(baseline_seconds * 1e9)
    if baseline_start_ns is None and baseline_start_s is not None:
        start_t = rows[0]["t_ns"]
        if start_t is not None:
            baseline_start_ns = int(start_t + baseline_start_s * 1e9)

    baseline_indices: Optional[Tuple[int, int]] = None
    if contact_thresh is None:
        if baseline_start_ns is not None:
            start = baseline_start_ns
            end = baseline_start_ns + duration_ns
            indices = [i for i, r in enumerate(rows) if r["t_ns"] is not None and start <= r["t_ns"] <= end]
            if not indices:
                sys.stderr.write("[WARN] Baseline window empty, falling back to auto.\n")
            else:
                baseline_indices = (indices[0], indices[-1])
        if baseline_indices is None:
            baseline_indices = _compute_baseline_window(rows, duration_ns, min_stationary_frac)

    baseline_values: List[float] = []
    if contact_thresh is None and baseline_indices is not None:
        i, j = baseline_indices
        baseline_values = [
            r["force_norm"] for r in rows[i : j + 1] if r.get("force_norm") is not None
        ]

    if contact_thresh is None:
        if not baseline_values:
            sys.stderr.write("[WARN] Baseline values empty. contact_on will be blank.\n")
            contact_thresh = None
        else:
            med = _median(baseline_values)
            mad = _mad(baseline_values, med) if med is not None else None
            if med is None or mad is None:
                contact_thresh = None
            else:
                sigma = 1.4826 * mad
                contact_thresh = med + contact_k * sigma
                sys.stderr.write(
                    f"[INFO] Baseline median={med:.6g}, MAD={mad:.6g}, "
                    f"contact_thresh={contact_thresh:.6g} (k={contact_k}).\n"
                )

    # Output
    out_header = [
        "t_ns",
        "ee_pos_x",
        "ee_pos_y",
        "ee_pos_z",
        "ee_quat_x",
        "ee_quat_y",
        "ee_quat_z",
        "ee_quat_w",
        "ee_vel_x",
        "ee_vel_y",
        "ee_vel_z",
        "ee_omega_x",
        "ee_omega_y",
        "ee_omega_z",
        "wrench_fx",
        "wrench_fy",
        "wrench_fz",
        "wrench_tx",
        "wrench_ty",
        "wrench_tz",
    ]
    out_header += [f"q{i}" for i in range(1, 8)]
    out_header += [f"dq{i}" for i in range(1, 8)]
    out_header += [f"tau_ext{i}" for i in range(1, 8)]
    if include_tau_ext_raw:
        out_header += [f"tau_ext_raw{i}" for i in range(1, 8)]
    out_header += [
        "gripper_width",
        "gripper_speed",
        "gripper_is_moving",
        "force_norm",
        "contact_on",
        "robot_mode",
    ]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_header)
        writer.writeheader()
        for r in rows:
            out_row: Dict[str, str] = {}
            for key in out_header:
                if key == "contact_on":
                    if contact_thresh is None:
                        out_row[key] = ""
                    else:
                        fn = r.get("force_norm")
                        out_row[key] = "1" if fn is not None and fn >= contact_thresh else "0"
                elif key == "t_ns":
                    t_val = r.get("t_ns")
                    out_row[key] = "" if t_val is None else str(int(t_val))
                else:
                    out_row[key] = _format_value(r.get(key))
            writer.writerow(out_row)


def main() -> None:
    ap = argparse.ArgumentParser(description="Create canonical.csv from aligned.csv.")
    ap.add_argument("--input", required=True, help="Path to aligned.csv")
    ap.add_argument("--output", required=True, help="Path to canonical.csv")
    ap.add_argument("--baseline_seconds", type=float, default=3.0, help="Baseline window duration (s)")
    ap.add_argument("--baseline_start_ns", type=int, default=None, help="Baseline start time (ns)")
    ap.add_argument(
        "--baseline_start_s",
        type=float,
        default=None,
        help="Baseline start offset in seconds from first sample",
    )
    ap.add_argument(
        "--min_stationary_frac",
        type=float,
        default=0.9,
        help="Min stationary fraction for baseline auto selection",
    )
    ap.add_argument("--ee_speed_thresh", type=float, default=0.01, help="Stationary EE speed threshold (m/s)")
    ap.add_argument("--ee_omega_thresh", type=float, default=0.05, help="Stationary EE omega threshold (rad/s)")
    ap.add_argument("--joint_speed_thresh", type=float, default=0.1, help="Stationary joint speed norm threshold (rad/s)")
    ap.add_argument("--gripper_speed_thresh", type=float, default=0.002, help="Gripper speed threshold (m/s)")
    ap.add_argument("--contact_k", type=float, default=5.0, help="Threshold = median + k * (1.4826 * MAD)")
    ap.add_argument("--contact_thresh", type=float, default=None, help="Override contact threshold (N)")
    ap.add_argument("--include_tau_ext_raw", action="store_true", default=True, help="Include tau_ext_raw1..7")
    ap.add_argument("--exclude_tau_ext_raw", action="store_true", help="Exclude tau_ext_raw1..7")
    args = ap.parse_args()

    include_tau_ext_raw = args.include_tau_ext_raw and not args.exclude_tau_ext_raw

    make_canonical(
        input_path=os.path.abspath(os.path.expanduser(args.input)),
        output_path=os.path.abspath(os.path.expanduser(args.output)),
        baseline_seconds=args.baseline_seconds,
        baseline_start_ns=args.baseline_start_ns,
        baseline_start_s=args.baseline_start_s,
        min_stationary_frac=args.min_stationary_frac,
        ee_speed_thresh=args.ee_speed_thresh,
        ee_omega_thresh=args.ee_omega_thresh,
        joint_speed_thresh=args.joint_speed_thresh,
        gripper_speed_thresh=args.gripper_speed_thresh,
        contact_k=args.contact_k,
        contact_thresh=args.contact_thresh,
        include_tau_ext_raw=include_tau_ext_raw,
    )


if __name__ == "__main__":
    main()
