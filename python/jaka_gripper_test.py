import argparse
import time
from typing import Sequence

import jkrc

from jaka_connect import ROBOT_IP, RobotPowerManager, ensure_ok
from gripper_controller import GripperController


def parse_pose(values: Sequence[float], expected_len: int, name: str) -> tuple[float, ...]:
    if len(values) != expected_len:
        raise ValueError(f"{name} expects {expected_len} values, got {len(values)}")
    return tuple(float(v) for v in values)


def pose_is_zero(pose: Sequence[float]) -> bool:
    return all(abs(v) < 1e-9 for v in pose)


def main() -> int:
    parser = argparse.ArgumentParser(description="Integrated JAKA pick-and-place demo with 4-state gripper.")
    parser.add_argument("--ip", default=ROBOT_IP, help="Robot controller IP")

    # 默认上电和使能，无需手动加参数
    parser.add_argument("--power-on", action="store_true", default=True, help="Power on the robot before the demo")
    parser.add_argument("--enable", action="store_true", default=True, help="Enable the robot before the demo")

    parser.add_argument(
        "--pre-joint",
        nargs=6,
        type=float,
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="Absolute joint pose for pre-grasp. All zeros means skip this step.",
    )
    parser.add_argument(
        "--place-joint",
        nargs=6,
        type=float,
        default=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
        help="Absolute joint pose for place position. All zeros means skip this step.",
    )
    parser.add_argument(
        "--approach-linear",
        nargs=6,
        type=float,
        default=(0.0, 0.0, -20.0, 0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="Incremental Cartesian approach motion for grasp.",
    )
    parser.add_argument(
        "--retreat-linear",
        nargs=6,
        type=float,
        default=(0.0, 0.0, 20.0, 0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z", "RX", "RY", "RZ"),
        help="Incremental Cartesian retreat motion after grasp.",
    )

    parser.add_argument("--joint-speed", type=float, default=0.1, help="Joint motion speed ratio")
    parser.add_argument("--linear-speed", type=float, default=10.0, help="Linear motion speed")

    # 夹爪参数
    parser.add_argument(
        "--gripper-io-type",
        type=int,
        default=0,  # 0=控制柜IO，1=工具IO
        help="IO type: 0=IO_CABINET, 1=IO_TOOL",
    )
    parser.add_argument(
        "--gripper-hold-seconds",
        type=float,
        default=1.0,
        help="Wait time after gripper actions",
    )

    # 新增 --dry-run，默认不启用，这样不加参数就会执行
    parser.add_argument("--dry-run", action="store_true", help="Dry run only (no motion, no gripper)")

    args = parser.parse_args()

    manager = RobotPowerManager(args.ip)
    robot = manager.robot

    pre_joint = parse_pose(args.pre_joint, 6, "pre-joint")
    place_joint = parse_pose(args.place_joint, 6, "place-joint")
    approach_linear = parse_pose(args.approach_linear, 6, "approach-linear")
    retreat_linear = parse_pose(args.retreat_linear, 6, "retreat-linear")

    print(f"Connecting to robot at {args.ip}")
    print(f"pre_joint={pre_joint}")
    print(f"approach_linear={approach_linear}")
    print(f"retreat_linear={retreat_linear}")
    print(f"place_joint={place_joint}")
    print(f"gripper_io_type={args.gripper_io_type}, hold_seconds={args.gripper_hold_seconds}")
    print(f"dry_run={args.dry_run}")

    try:
        if not manager.connect():
            return 1

        if args.power_on:
            if not manager.power_on():
                return 1

        if args.enable:
            if not manager.enable():
                return 1

        # 创建夹爪控制器
        gripper = GripperController(robot, io_type=args.gripper_io_type)
        print(f"夹爪控制器已初始化，当前状态: {gripper.get_current_state()}")

        print(f"actual_joint_position: {robot.get_actual_joint_position()}")
        print(f"actual_tcp_position: {robot.get_actual_tcp_position()}")

        # 如果是干运行，则跳过所有动作
        if args.dry_run:
            print("Dry run mode. No motion or gripper commands will be sent.")
            return 0

        # ----- 步骤1: 张开夹爪 (00) -----
        print("\n[步骤1] 张开夹爪 (00)")
        gripper.open_default()
        time.sleep(args.gripper_hold_seconds)

        # ----- 步骤2: 移动到预抓取关节位置（可选）-----
        if not pose_is_zero(pre_joint):
            print(f"[步骤2] 移动到预抓取关节位置: {pre_joint}")
            ensure_ok(
                "move_pre_grasp_joint",
                robot.joint_move(pre_joint, 0, True, args.joint_speed),
            )

        # ----- 步骤3: 直线接近（增量）-----
        if not pose_is_zero(approach_linear):
            print(f"[步骤3] 直线接近: {approach_linear}")
            ensure_ok(
                "move_approach_linear",
                robot.linear_move(approach_linear, 1, True, args.linear_speed),
            )

        # ----- 步骤4: 抓取 - 夹紧 (11) -----
        print("[步骤4] 夹紧夹爪 (11)")
        gripper.close_full()
        time.sleep(args.gripper_hold_seconds)

        # ----- 步骤5: 直线抬升（增量）-----
        if not pose_is_zero(retreat_linear):
            print(f"[步骤5] 直线抬升: {retreat_linear}")
            ensure_ok(
                "move_retreat_linear",
                robot.linear_move(retreat_linear, 1, True, args.linear_speed),
            )

        # ----- 步骤6: 移动到放置关节位置（可选）-----
        if not pose_is_zero(place_joint):
            print(f"[步骤6] 移动到放置关节位置: {place_joint}")
            ensure_ok(
                "move_place_joint",
                robot.joint_move(place_joint, 0, True, args.joint_speed),
            )

        # ----- 步骤7: 释放 - 张开 (00) -----
        print("[步骤7] 张开夹爪释放 (00)")
        gripper.open_default()
        time.sleep(args.gripper_hold_seconds)

        print(f"final_joint_position: {robot.get_actual_joint_position()}")
        print(f"final_tcp_position: {robot.get_actual_tcp_position()}")
        print("\n[完成] 夹爪最终状态:", gripper.get_current_state())
        return 0
    finally:
        manager.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())