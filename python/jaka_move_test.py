import argparse
from typing import Sequence

import jkrc

from jaka_connect import ROBOT_IP, RobotPowerManager, ensure_ok


def parse_pose(values: Sequence[float], expected_len: int, name: str) -> tuple[float, ...]:
    if len(values) != expected_len:
        raise ValueError(f"{name} expects {expected_len} values, got {len(values)}")
    return tuple(float(v) for v in values)


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal safe motion test for a JAKA robot.")
    parser.add_argument("--ip", default=ROBOT_IP, help="Robot controller IP")
    # 将默认值改为 True，这样不加参数时也会上电和使能
    parser.add_argument("--power-on", action="store_true", default=True, help="Power on the robot before motion")
    parser.add_argument("--enable", action="store_true", default=True, help="Enable the robot before motion")
    parser.add_argument(
        "--mode",
        choices=["joint", "linear"],
        default="joint",
        help="Use joint-space increment or Cartesian increment",
    )
    # 默认 pose 设为非零小量：关节1增加 0.1 弧度（约5.7°）
    parser.add_argument(
        "--pose",
        nargs=6,
        type=float,
        default=(0.1, 0.0, 0.0, 0.0, 0.0, 0.0),
        metavar=("V1", "V2", "V3", "V4", "V5", "V6"),
        help="Target increment for the selected mode. Joint mode uses radians; linear mode uses x y z rx ry rz.",
    )
    # 默认速度 0.1 rad/s（很慢，安全）
    parser.add_argument("--speed", type=float, default=0.1, help="Joint speed ratio or linear speed")
    # 改为 --dry-run，默认 False（即默认执行运动）
    parser.add_argument("--dry-run", action="store_true", help="Dry run only (no motion)")
    args = parser.parse_args()

    manager = RobotPowerManager(args.ip)
    robot = manager.robot
    pose = parse_pose(args.pose, 6, "pose")

    print(f"Connecting to robot at {args.ip}")
    print(f"Requested mode={args.mode}, pose={pose}, speed={args.speed}, dry_run={args.dry_run}")

    try:
        if not manager.connect():
            return 1

        if args.power_on:
            if not manager.power_on():
                return 1

        if args.enable:
            if not manager.enable():
                return 1

        joint_result = robot.get_actual_joint_position()
        tcp_result = robot.get_actual_tcp_position()
        print(f"actual_joint_position: {joint_result}")
        print(f"actual_tcp_position: {tcp_result}")

        if args.dry_run:
            print("Dry run only. No motion will be sent.")
            return 0

        if args.mode == "joint":
            # 使用数字 1 表示增量模式
            ensure_ok(
                "joint_move",
                robot.joint_move(pose, 1, True, args.speed),
            )
        else:
            ensure_ok(
                "linear_move",
                robot.linear_move(pose, 1, True, args.speed),
            )

        print(f"post_move_joint_position: {robot.get_actual_joint_position()}")
        print(f"post_move_tcp_position: {robot.get_actual_tcp_position()}")
        return 0
    finally:
        manager.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())