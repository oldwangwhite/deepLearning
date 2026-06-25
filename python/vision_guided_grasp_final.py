import time
import math
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
import pyaudio
import json
from vosk import Model, KaldiRecognizer
import threading

from jaka_connect import RobotPowerManager, ensure_ok
from gripper_controller import GripperController

# ===================================================================
# ★★★ 用户可调参数 ★★★
# ===================================================================
ROBOT_IP = "10.42.0.216"
CAMERA_OFFSET_Z = 160.0
SAFE_GAP = 8
MOVE_SPEED_XY = 200
MOVE_SPEED_Z = 100
LIFT_HEIGHT = 150
TARGET_IDS = [1, 2, 3, 4]
INFERENCE_INTERVAL = 3
INPUT_SIZE = (320, 240)
CONFIDENCE_THRESHOLD = 0.3
OFFSET_X = 10.0
OFFSET_Y = -90.0  # 0物品在左，-50物品在右边
OFFSET_Z = 10.0
MAX_DROP = 200
PLACE_Z = 20.0
PLACE_LIFT_HEIGHT = 100
VOSK_MODEL_PATH = "vosk-model-cn-0.22"

# ★ 固定回家位姿（笛卡尔坐标，单位mm和弧度）★
HOME_POSE = [
    357.309,
    -120.083,
    167.811,
    math.radians(-178.673),
    math.radians(-0.417),
    math.radians(-45.970)
]
# ===================================================================

H = np.load("homography_matrix.npy")
clicked_point = None
clicked_flag = False

INIT_JOINT_DEG = [-1.273, 72.682, 111.628, 84.460, -89.350, -45.301]
INIT_JOINT_RAD = [math.radians(deg) for deg in INIT_JOINT_DEG]

# ---------- 视觉辅助函数 ----------
def pixel_to_robot(u, v):
    src = np.array([[[u, v]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, H)
    return float(dst[0][0][0]), float(dst[0][0][1])

def check_workspace(x, y, z):
    x_min, x_max = -800, 800
    y_min, y_max = -450, 450
    z_min, z_max = -50, 450
    if not (x_min <= x <= x_max):
        raise ValueError(f"X={x:.1f} 超出工作空间")
    if not (y_min <= y <= y_max):
        raise ValueError(f"Y={y:.1f} 超出工作空间")
    if not (z_min <= z <= z_max):
        raise ValueError(f"Z={z:.1f} 超出工作空间")
    if z < 10:
        print(f"⚠️ Z={z:.1f}mm 较低，注意碰撞！")

def get_depth_from_box(depth_img, x1, y1, x2, y2):
    h, w = depth_img.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half_w = int((x2 - x1) * 0.2)
    half_h = int((y2 - y1) * 0.2)
    roi = depth_img[cy-half_h:cy+half_h, cx-half_w:cx+half_w]
    valid = roi[(roi > 0) & (roi < 2000)]
    return np.median(valid) if valid.size > 0 else 0.0

def mouse_callback(event, x, y, flags, param):
    global clicked_point, clicked_flag
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_point = (x, y)
        clicked_flag = True
        print(f"点击位置像素坐标: ({x}, {y})")

# ---------- 语音控制类 ----------
class VoiceController:
    def __init__(self, model_path=VOSK_MODEL_PATH):
        self.model_path = model_path
        self.model = None
        self.recognizer = None
        self.is_listening = False
        self.command_callback = None
        self.listen_thread = None
        self._initialized = False

    def _init_model(self):
        if self._initialized:
            return
        try:
            print("⏳ 加载语音模型...")
            self.model = Model(self.model_path)
            self.recognizer = KaldiRecognizer(self.model, 16000)
            self._initialized = True
            print("✅ 语音模型加载完成")
        except Exception as e:
            print(f"❌ 语音模型加载失败: {e}")

    def set_callback(self, callback):
        self.command_callback = callback

    def listen_loop(self):
        self._init_model()
        if not self._initialized:
            print("❌ 语音模型未初始化，监听无法启动")
            return
        p = pyaudio.PyAudio()
        try:
            stream = p.open(format=pyaudio.paInt16,
                            channels=1,
                            rate=16000,
                            input=True,
                            frames_per_buffer=4000)
        except Exception as e:
            print(f"❌ 打开麦克风失败: {e}")
            return
        print("🎤 语音监听已启动（请说出：抓取、放置、回家、停止）")
        self.is_listening = True
        while self.is_listening:
            try:
                data = stream.read(4000, exception_on_overflow=False)
                if not data:
                    continue
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = result.get("text", "")
                    if text:
                        print(f"📝 识别结果: {text}")
                        self._match_command(text)
            except Exception as e:
                print(f"⚠️ 识别异常: {e}")
                time.sleep(0.1)
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("🛑 语音监听已停止")

    def _match_command(self, text):
        mapping = {
            "抓取": "grasp", "抓": "grasp", "拿起": "grasp",
            "放置": "place", "放": "place", "放下": "place",
            "回家": "home", "回": "home",
            "停止": "stop", "停": "stop"
        }
        for key, cmd in mapping.items():
            if key in text:
                print(f"✅ 匹配指令: {cmd}")
                if self.command_callback:
                    self.command_callback(cmd)
                return
        print(f"⚠️ 未匹配: {text}")

    def start_listening(self, callback=None):
        if callback:
            self.set_callback(callback)
        self.stop_listening()
        self.listen_thread = threading.Thread(target=self.listen_loop, daemon=True)
        self.listen_thread.start()
        print("🎤 语音监听线程已启动")
        return self.listen_thread

    def stop_listening(self):
        self.is_listening = False
        if self.listen_thread and self.listen_thread.is_alive():
            self.listen_thread.join(timeout=1.5)

# ---------- 机械臂动作函数 ----------
def perform_grasp(robot, gripper, pipeline, model):
    print("\n🔍 开始抓取...")
    target_info = None
    for _ in range(30):
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue
        frame = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())
        small_frame = cv2.resize(frame, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        results = model(small_frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        scale_x = 640 / INPUT_SIZE[0]
        scale_y = 480 / INPUT_SIZE[1]
        for r in results:
            boxes = r.boxes
            if boxes is not None:
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls_id not in TARGET_IDS or conf < 0.3:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    x1 = int(x1 * scale_x)
                    y1 = int(y1 * scale_y)
                    x2 = int(x2 * scale_x)
                    y2 = int(y2 * scale_y)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(640, x2), min(480, y2)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    depth_mm = get_depth_from_box(depth_img, x1, y1, x2, y2)
                    if depth_mm <= 0:
                        continue
                    target_info = {
                        'center': (cx, cy),
                        'depth_mm': depth_mm,
                        'name': model.names[cls_id],
                        'conf': conf,
                    }
                    break
            if target_info:
                break
        if target_info:
            break
        time.sleep(0.01)

    if target_info is None:
        print("❌ 未检测到目标")
        return False, None

    u, v = target_info['center']
    depth_mm = target_info['depth_mm']
    target_x, target_y = pixel_to_robot(u, v)
    target_x += OFFSET_X
    target_y += OFFSET_Y

    current_pos = robot.get_actual_tcp_position()[1]
    current_x, current_y, current_z = current_pos[0], current_pos[1], current_pos[2]

    drop_distance = depth_mm - CAMERA_OFFSET_Z - SAFE_GAP
    if drop_distance < 0:
        drop_distance = 0
    if drop_distance > MAX_DROP:
        drop_distance = MAX_DROP
    target_z = current_z - drop_distance + OFFSET_Z

    try:
        check_workspace(target_x, target_y, target_z)
    except ValueError as e:
        print(f"❌ 目标超出工作空间: {e}")
        return False, None

    rx, ry, rz = current_pos[3], current_pos[4], current_pos[5]
    LIFT_SAFE = 30
    pre_lift_z = current_z + LIFT_SAFE

    print(f"抓取位: X={target_x:.1f}, Y={target_y:.1f}, Z={target_z:.1f}")

    gripper.open_default()
    time.sleep(0.3)

    dz_lift = pre_lift_z - current_pos[2]
    if abs(dz_lift) > 1:
        ensure_ok("move_lift", robot.linear_move([0, 0, dz_lift, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    current_pos = robot.get_actual_tcp_position()[1]
    dx = target_x - current_pos[0]
    dy = target_y - current_pos[1]
    if abs(dx) > 1 or abs(dy) > 1:
        ensure_ok("move_xy", robot.linear_move([dx, dy, 0, 0, 0, 0], 1, True, MOVE_SPEED_XY))

    current_pos = robot.get_actual_tcp_position()[1]
    dz_down = target_z - current_pos[2]
    if abs(dz_down) > 1:
        ensure_ok("move_down", robot.linear_move([0, 0, dz_down, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    gripper.close_full()
    time.sleep(0.5)

    ensure_ok("move_up", robot.linear_move([0, 0, LIFT_HEIGHT, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    print("✅ 抓取完成")
    return True, {'target_x': target_x, 'target_y': target_y, 'target_z': target_z,
                  'rx': rx, 'ry': ry, 'rz': rz, 'lift_z': target_z + LIFT_HEIGHT}

def perform_place(robot, gripper, pipeline, home_pos):
    global clicked_point, clicked_flag
    print("\n--- 放置模式（点击画面选择位置）---")
    clicked_point = None
    clicked_flag = False
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        frame = np.asanyarray(color_frame.get_data())
        display = frame.copy()
        cv2.putText(display, "Click to choose place position", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if clicked_point is not None:
            cv2.circle(display, clicked_point, 8, (0, 0, 255), -1)
            cv2.putText(display, f"({clicked_point[0]}, {clicked_point[1]})",
                        (clicked_point[0]+10, clicked_point[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow('视觉抓取', display)
        key = cv2.waitKey(50) & 0xFF
        if key == ord('q'):
            print("取消放置")
            return False
        if clicked_flag and clicked_point is not None:
            print("✅ 已接收点击位置")
            break

    click_pixel = clicked_point
    place_x, place_y = pixel_to_robot(click_pixel[0], click_pixel[1])
    place_x += OFFSET_X
    place_y += OFFSET_Y
    print(f"放置目标: X={place_x:.1f}, Y={place_y:.1f}")

    try:
        check_workspace(place_x, place_y, PLACE_Z)
    except ValueError as e:
        print(f"❌ 放置点超出: {e}")
        return False

    current_pos = robot.get_actual_tcp_position()[1]
    SAFE_LIFT = 50
    ensure_ok("lift_for_place", robot.linear_move([0, 0, SAFE_LIFT, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    current_pos = robot.get_actual_tcp_position()[1]
    dx = place_x - current_pos[0]
    dy = place_y - current_pos[1]
    if abs(dx) > 1 or abs(dy) > 1:
        ensure_ok("move_place_xy", robot.linear_move([dx, dy, 0, 0, 0, 0], 1, True, MOVE_SPEED_XY))

    current_pos = robot.get_actual_tcp_position()[1]
    dz_down = PLACE_Z - current_pos[2]
    if abs(dz_down) > 1:
        ensure_ok("move_place_down", robot.linear_move([0, 0, dz_down, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    gripper.open_default()
    time.sleep(0.5)

    ensure_ok("lift_after_place", robot.linear_move([0, 0, PLACE_LIFT_HEIGHT, 0, 0, 0], 1, True, MOVE_SPEED_Z))

    # ★ 移除自动回家，等待语音指令 ★
    return True

# ★ 修改回家函数：移动到固定的 HOME_POSE ★
def go_home(robot):
    print("返回初始位...")
    current_pos = robot.get_actual_tcp_position()[1]
    # 先抬升到安全高度（比目标Z高50mm）
    lift_z = max(current_pos[2], HOME_POSE[2]) + 50
    # 抬升
    ensure_ok("lift_home", robot.linear_move([0, 0, lift_z - current_pos[2], 0, 0, 0], 1, True, MOVE_SPEED_Z))
    # 移动到目标位姿（绝对模式）
    ensure_ok("move_home", robot.linear_move(HOME_POSE, 0, True, MOVE_SPEED_XY))
    print("已回到初始位。")

def init_camera(pipeline):
    print("⏳ 初始化相机...")
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    try:
        pipeline.start(config)
    except Exception as e:
        print(f"❌ 相机启动失败: {e}")
        return False
    for i in range(5):
        print(f"⏳ 相机预热中... ({i+1}/5)")
        try:
            frames = pipeline.wait_for_frames(timeout_ms=3000)
            if frames:
                print("✅ 相机已就绪")
                return True
        except Exception as e:
            print(f"  等待超时: {e}")
            continue
    return False

# ---------- 主程序 ----------
def main():
    manager = RobotPowerManager(ROBOT_IP)
    manager.connect()
    manager.power_on()
    manager.enable()
    robot = manager.robot
    gripper = GripperController(robot, io_type=0)

    print("机械臂已就绪！")
    # 记录当前位姿（仅用于显示，回家使用固定的 HOME_POSE）
    current_pos = robot.get_actual_tcp_position()[1]
    print(f"当前位姿: X={current_pos[0]:.1f}, Y={current_pos[1]:.1f}, Z={current_pos[2]:.1f}")

    # 相机初始化
    pipeline = rs.pipeline()
    if not init_camera(pipeline):
        print("❌ 相机初始化失败，请检查连接")
        manager.shutdown()
        return

    model = YOLO('runs/detect/train/weights/best.pt')
    print("模型类别映射:", model.names)

    cv2.namedWindow('视觉抓取')
    cv2.setMouseCallback('视觉抓取', mouse_callback)

    # 语音控制
    voice = VoiceController()
    def voice_callback(command):
        print(f"\n🔊 语音指令: {command}")
        if command == "grasp":
            success, _ = perform_grasp(robot, gripper, pipeline, model)
            if success:
                print("抓取成功，物体已夹持。说 '放置' 放下。")
        elif command == "place":
            perform_place(robot, gripper, pipeline, current_pos)
        elif command == "home":
            go_home(robot)   # 使用新的 go_home 函数
        elif command == "stop":
            print("紧急停止！")
            robot.motion_abort()
            gripper.open_default()

    voice.start_listening(callback=voice_callback)
    print("\n🎤 语音控制已启动！")
    print("  说 '抓取' → 自动识别并抓取目标")
    print("  说 '放置' → 点击画面选择放置位置（完成后不会自动回家）")
    print("  说 '回家' → 回到初始位置（固定位姿）")
    print("  说 '停止' → 紧急停止")
    print("  按 'q' 退出程序")

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                frame = np.asanyarray(color_frame.get_data())
                cv2.imshow('视觉抓取', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        voice.stop_listening()
        pipeline.stop()
        cv2.destroyAllWindows()
        manager.shutdown()
        print("程序结束。")

if __name__ == "__main__":
    main()