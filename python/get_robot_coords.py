import time
from jaka_connect import RobotPowerManager

def main():
    manager = RobotPowerManager("10.42.0.216")
    manager.connect()
    manager.power_on()
    manager.enable()
    robot = manager.robot

    print("=== 机械臂坐标采集工具 ===")
    print("操作说明：")
    print("  1. 手动移动机械臂（示教模式）使笔尖对准目标点")
    print("  2. 按 空格键 记录当前坐标")
    print("  3. 按 q 键 退出并打印所有已记录的坐标")
    print("  4. 按 c 键 清空已记录的点")
    print("-" * 40)

    recorded_points = []

    try:
        while True:
            # 获取当前TCP位置
            ret = robot.get_actual_tcp_position()
            if ret[0] != 0:
                print("获取位置失败，请检查连接")
                break

            x, y, z, rx, ry, rz = ret[1]
            # 实时显示当前位置（覆盖打印）
            print(f"\r当前TCP: X={x:7.1f} Y={y:7.1f} Z={z:7.1f}  已记录: {len(recorded_points)} 个点", end="")

            # 等待键盘输入（非阻塞方式，使用input需要回车，我们采用阻塞式但带提示）
            # 为了更友好的交互，这里使用 input() 等待用户指令
            cmd = input("\n输入命令 (空格=记录, q=退出, c=清空): ").strip().lower()
            if cmd == ' ' or cmd == '':
                # 空格或直接回车记录
                recorded_points.append((x, y, z, rx, ry, rz))
                print(f"✅ 记录点 {len(recorded_points)}: X={x:.1f}, Y={y:.1f}, Z={z:.1f}")
            elif cmd == 'q':
                break
            elif cmd == 'c':
                recorded_points.clear()
                print("已清空所有记录")
            else:
                print("未知命令，请按 空格 记录， q 退出， c 清空")

    finally:
        manager.shutdown()
        print("\n=== 采集结束 ===")
        if recorded_points:
            print(f"共记录 {len(recorded_points)} 个点：")
            for i, (x, y, z, rx, ry, rz) in enumerate(recorded_points):
                print(f"点{i+1}: X={x:.1f}, Y={y:.1f}, Z={z:.1f}, RX={rx:.3f}, RY={ry:.3f}, RZ={rz:.3f}")
            print("\n可以直接复制以下格式到标定代码中：")
            print("robot_points = np.array([")
            for x, y, z, rx, ry, rz in recorded_points:
                print(f"    [{x:.1f}, {y:.1f}],")
            print("], dtype=np.float32)")
        else:
            print("未记录任何点")

if __name__ == "__main__":
    main()