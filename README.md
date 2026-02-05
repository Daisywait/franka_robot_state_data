```mermaid
flowchart TD
  A[准备环境 - 启动 ROS2 - 机械臂 夹爪 TF 正常发布] --> B[record.py 录制 rosbag 可选 导出 CSV]

  B -->|rosbag2| C[(bag 目录 *.db3 + metadata.yaml)]
  B -->|topic CSV| D[(原始 CSV 每个 topic 一份)]

  C --> E[ros2 bag play 离线回放 可选 从 bag 导出 CSV]
  E --> D

  D --> F[align_csv.py 多 topic 时间戳对齐 TF 派生量计算]
  F --> G[(aligned.csv 宽表 对齐后)]

  G --> H[make_canonical.py 字段标准化 派生特征 + 接触阈值]
  H --> I[(canonical.csv 学习 分析友好)]

  subgraph S1[record.py 主要输入 topic]
    T1[topic: /joint_states 关节 q dq + 夹爪关节]
    T2[topic: /franka_robot_state_broadcaster/robot_state q dq tau_ext_hat_filtered 等]
    T2b[topic: /franka_robot_state_broadcaster/current_pose 末端位姿 直接话题]
    T3[topic: /franka_robot_state_broadcaster/external_wrench_in_base_frame 外力 外矩估计]
    T4[topic: /franka_robot_state_broadcaster/external_joint_torques 外力矩代理 原始]
    T5[topic: /tf, /tf_static ee pose finger tips 用于 ee_pose 与 gripper_width]
  end

  S1 --> B

  subgraph S2[align_csv.py 输出派生量]
    P1[ee_pose pos quat 由 TF ee_parent 到 ee_child]
    P2[gripper_width 由左右 finger_tip 距离]
  end
  F --> S2

  subgraph S3[make_canonical.py 输出关键列]
    O1[q1..q7, dq1..dq7]
    O2[tau_ext1..7 默认 filtered 可选 tau_ext_raw1..7]
    O3[ee_pos quat, ee_twist 若有]
    O4[wrench force torque + force_norm]
    O5[contact_on 基于空载静止窗口阈值]
    O6[gripper_width, gripper_speed, gripper_is_moving]
  end
  H --> S3
```

**canonical.csv 字段说明**
| 字段 | 含义 |
| --- | --- |
| t_ns | 时间戳（纳秒） |
| ee_pos_x | 末端位置 x |
| ee_pos_y | 末端位置 y |
| ee_pos_z | 末端位置 z |
| ee_quat_x | 末端姿态四元数 x |
| ee_quat_y | 末端姿态四元数 y |
| ee_quat_z | 末端姿态四元数 z |
| ee_quat_w | 末端姿态四元数 w |
| ee_vel_x | 末端线速度 x |
| ee_vel_y | 末端线速度 y |
| ee_vel_z | 末端线速度 z |
| ee_omega_x | 末端角速度 x |
| ee_omega_y | 末端角速度 y |
| ee_omega_z | 末端角速度 z |
| wrench_fx | 外力 x |
| wrench_fy | 外力 y |
| wrench_fz | 外力 z |
| wrench_tx | 外力矩 x |
| wrench_ty | 外力矩 y |
| wrench_tz | 外力矩 z |
| q1 | 关节 1 位置 |
| q2 | 关节 2 位置 |
| q3 | 关节 3 位置 |
| q4 | 关节 4 位置 |
| q5 | 关节 5 位置 |
| q6 | 关节 6 位置 |
| q7 | 关节 7 位置 |
| dq1 | 关节 1 速度 |
| dq2 | 关节 2 速度 |
| dq3 | 关节 3 速度 |
| dq4 | 关节 4 速度 |
| dq5 | 关节 5 速度 |
| dq6 | 关节 6 速度 |
| dq7 | 关节 7 速度 |
| tau_ext1 | 关节 1 外力矩（filtered） |
| tau_ext2 | 关节 2 外力矩（filtered） |
| tau_ext3 | 关节 3 外力矩（filtered） |
| tau_ext4 | 关节 4 外力矩（filtered） |
| tau_ext5 | 关节 5 外力矩（filtered） |
| tau_ext6 | 关节 6 外力矩（filtered） |
| tau_ext7 | 关节 7 外力矩（filtered） |
| tau_ext_raw1 | 关节 1 外力矩（raw） |
| tau_ext_raw2 | 关节 2 外力矩（raw） |
| tau_ext_raw3 | 关节 3 外力矩（raw） |
| tau_ext_raw4 | 关节 4 外力矩（raw） |
| tau_ext_raw5 | 关节 5 外力矩（raw） |
| tau_ext_raw6 | 关节 6 外力矩（raw） |
| tau_ext_raw7 | 关节 7 外力矩（raw） |
| gripper_width | 夹爪开度 |
| gripper_speed | 夹爪开合速度 |
| gripper_is_moving | 夹爪是否在运动（0/1） |
| force_norm | 外力模长 |
| contact_on | 接触标记（0/1，基于静止空载阈值） |
| robot_mode | 机器人模式码（libfranka RobotMode：0 Other，1 Idle，2 Move，3 Guiding，4 Reflex，5 User Stopped，6 Automatic Error Recovery） |
