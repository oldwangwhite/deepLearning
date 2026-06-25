import sys
import os

# 强制添加SDK路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
SDK_DIR = os.path.join(PROJECT_ROOT, 'sdk')
if SDK_DIR not in sys.path:
    sys.path.insert(0, SDK_DIR)

import jkrc
import time
import signal
import atexit

ROBOT_IP = "10.42.0.216"


def ensure_ok(action, ret):
    """检查 SDK 返回值，非 0 错误码时抛出异常。"""
    if not isinstance(ret, (list, tuple)) or not ret:
        raise RuntimeError(f"{action} returned unexpected result: {ret!r}")
    if ret[0] != 0:
        raise RuntimeError(f"{action} failed with error code {ret[0]}: {ret!r}")
    return ret

class RobotPowerManager:
    """机械臂上电使能管理器，程序退出时自动断开"""

    def __init__(self, ip=ROBOT_IP):
        self.robot = jkrc.RC(ip)
        self.connected = False
        self.powered = False
        self.enabled = False

        # 注册退出清理
        atexit.register(self.shutdown)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        print("\n[信号] 收到中断信号，准备断开...")
        self.shutdown()
        sys.exit(0)

    def connect(self):
        """连接机械臂"""
        print("[机械臂] 正在连接...")
        ret = self.robot.login()
        if ret[0] != 0:
            print(f"[错误] 登录失败，错误码: {ret[0]}")
            return False
        self.connected = True
        print("[机械臂] 登录成功")
        return True

    def power_on(self):
        """上电"""
        print("[机械臂] 正在上电...")
        ret = self.robot.power_on()
        if ret[0] != 0:
            print(f"[错误] 上电失败，错误码: {ret[0]}")
            return False
        self.powered = True
        print("[机械臂] 上电成功，等待8秒稳定...")
        time.sleep(8)
        return True

    def enable(self):
        """使能"""
        print("[机械臂] 正在使能...")
        ret = self.robot.enable_robot()
        if ret[0] != 0:
            print(f"[错误] 使能失败，错误码: {ret[0]}")
            return False
        self.enabled = True
        print("[机械臂] 使能成功！")
        return True

    def get_status(self):
        """获取当前状态"""
        ret = self.robot.get_robot_status()
        if ret[0] == 0:
            s = ret[1]
            print("\n【当前状态】")
            print(f"  错误码: {s[0]}")
            print(f"  到位标志: {s[1]}")
            print(f"  上电标志: {s[2]}")
            print(f"  使能标志: {s[3]}")
            print(f"  碰撞检测: {s[6]}")
            print(f"  拖拽状态: {s[7]}")

        ret = self.robot.get_actual_tcp_position()
        if ret[0] == 0:
            p = ret[1]
            print(f"\n【TCP位姿】")
            print(f"  位置: x={p[0]:.2f}, y={p[1]:.2f}, z={p[2]:.2f}")
            print(f"  姿态: rx={p[3]:.4f}, ry={p[4]:.4f}, rz={p[5]:.4f}")

    def shutdown(self):
        """断开连接（按顺序：去使能 -> 下电 -> 登出）"""
        if self.enabled:
            print("[机械臂] 正在去使能...")
            self.robot.disable_robot()
            self.enabled = False
            time.sleep(1)

        if self.powered:
            print("[机械臂] 正在下电...")
            self.robot.power_off()
            self.powered = False
            time.sleep(1)

        if self.connected:
            print("[机械臂] 正在登出...")
            self.robot.logout()
            self.connected = False

        print("[机械臂] 已安全断开")

    def run(self):
        """主流程：上电使能后保持运行，等待用户退出"""
        print("=" * 50)
        print("机械臂上电使能工具")
        print("=" * 50)

        if not self.connect():
            return

        if not self.power_on():
            self.shutdown()
            return

        if not self.enable():
            self.shutdown()
            return

        print("\n" + "=" * 50)
        print("机械臂已上电使能！")
        print("=" * 50)

        self.get_status()

        print("\n【操作提示】")
        print("  - 按 Ctrl+C 或关闭终端即可断开")
        print("  - 程序会自动执行：去使能 -> 下电 -> 登出")
        print("\n机械臂保持使能状态，等待指令...")

        # 保持运行，定期打印状态
        try:
            while True:
                time.sleep(5)
                ret = self.robot.get_robot_status()
                if ret[0] == 0:
                    s = ret[1]
                    print(f"[状态] 上电:{s[2]} 使能:{s[3]} 到位:{s[1]}", end="\r")
        except KeyboardInterrupt:
            pass


def main():
    manager = RobotPowerManager()
    manager.run()


if __name__ == "__main__":
    main()
