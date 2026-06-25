import time


class GripperController:
    """
    爪子控制逻辑（两个数字输出 DO0 和 DO1）：
    - DO1 | DO0 | 状态
    -  0  |  0  | 默认张开（初始状态）
    -  1  |  0  | 合并 60°（半闭合）
    -  0  |  1  | 合并 90°（较紧）
    -  1  |  1  | 夹紧（最紧）
    """

    # IO 类型常量
    IO_CABINET = 0  # 控制柜 IO
    IO_TOOL = 1     # 工具 IO

    def __init__(self, robot, io_type=IO_CABINET):
        """
        初始化夹爪控制器
        :param robot: JAKA 机器人实例
        :param io_type: IO 类型，0=控制柜，1=工具，默认控制柜
        """
        self.robot = robot
        self.io_type = io_type
        self.current_state = None  # 记录当前状态，避免重复设置

    def _set_do(self, do0: int, do1: int):
        """
        同时设置 DO0 和 DO1
        :param do0: DO0 的值 (0 或 1)
        :param do1: DO1 的值 (0 或 1)
        """
        # 确保值为 0 或 1
        do0 = 1 if do0 else 0
        do1 = 1 if do1 else 0

        self.robot.set_digital_output(self.io_type, 0, do0)
        self.robot.set_digital_output(self.io_type, 1, do1)

        # 记录当前状态
        self.current_state = (do1, do0)
        print(f"[夹爪] 设置 DO1={do1}, DO0={do0}")

    def open_default(self):
        """默认张开 - DO1=0, DO0=0 (00)"""
        self._set_do(0, 0)
        time.sleep(0.5)

    def close_60(self):
        """合并 60° - DO1=1, DO0=0 (10)"""
        self._set_do(0, 1)
        time.sleep(0.5)

    def close_90(self):
        """合并 90° - DO1=0, DO0=1 (01)"""
        self._set_do(1, 0)
        time.sleep(0.5)

    def close_full(self):
        """夹紧 - DO1=1, DO0=1 (11)"""
        self._set_do(1, 1)
        time.sleep(0.5)

    def release(self):
        """完全释放 (同 open_default)"""
        self.open_default()

    def close_by_level(self, level: int):
        """
        按等级闭合
        :param level: 0=张开, 1=60°, 2=90°, 3=夹紧
        """
        actions = {
            0: self.open_default,
            1: self.close_60,
            2: self.close_90,
            3: self.close_full,
        }
        if level in actions:
            actions[level]()
        else:
            raise ValueError(f"无效等级: {level}，有效值为 0-3")

    def get_current_state(self):
        """获取当前状态描述"""
        if self.current_state is None:
            return "未知 (未设置)"
        do1, do0 = self.current_state
        state_map = {
            (0, 0): "张开 (00)",
            (1, 0): "60° 半闭合 (10)",
            (0, 1): "90° 较紧 (01)",
            (1, 1): "夹紧 (11)",
        }
        return state_map.get((do1, do0), f"未知组合 ({do1},{do0})")