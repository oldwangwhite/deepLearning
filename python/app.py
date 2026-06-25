import time
import math
import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO
import threading
from flask import Flask, Response, render_template, jsonify, request
from flask_cors import CORS

from jaka_connect import RobotPowerManager, ensure_ok
from gripper_controller import GripperController

# ---- 导入语音控制（使用之前的 VoiceController） ----
from voice_controller import VoiceController  # 请确保你有这个文件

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
CONFIDENCE_THRESHOLD = 0.3
OFFSET_X = 10.0
OFFSET_Y = -90.0
OFFSET_Z = 10.0
MAX_DROP = 200
PLACE_Z = 20.0
PLACE_LIFT_HEIGHT = 100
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

# ---------- 全局变量 ----------
robot = None
gripper = None
pipeline = None
model = None
voice = None
manager = None
camera_running = False
latest_frame = None
frame_lock = threading.Lock()

# ---------- 日志列表 ----------
log_messages = []

def log_message(msg):
    log_messages.append(msg)
    if len(log_messages) > 100:
        log_messages.pop(0)
    print(msg)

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
        log_message(f"⚠️ Z={z:.1f}mm 较低，注意碰撞！")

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

# ---------- 机械臂动作函数 ----------
def perform_grasp():
    global robot, gripper, pipeline, model
    log_message("\n🔍 开始抓取...")
    target_info = None
    for _ in range(30):
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            continue
        frame = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())
        small_frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_LINEAR)
        results = model(small_frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        scale_x = 640 / 320
        scale_y = 480 / 240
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
        log_message("❌ 未检测到目标")
        return False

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
        log_message(f"❌ 目标超出工作空间: {e}")
        return False

    LIFT_SAFE = 30
    pre_lift_z = current_z + LIFT_SAFE

    log_message(f"抓取位: X={target_x:.1f}, Y={target_y:.1f}, Z={target_z:.1f}")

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

    log_message("✅ 抓取完成，物体已夹持。")
    return True

def perform_place():
    global robot, gripper, pipeline
    log_message("\n--- 放置模式（请在摄像头画面中点击选择放置位置）---")
    # 由于 Web 中无法直接点击 OpenCV 窗口，这里我们改为使用固定偏移或通过前端点击坐标
    # 简化：使用固定位置（例如当前相机视野中心对应的机械臂坐标）
    # 也可以由前端传入点击坐标（通过 AJAX），但暂时先使用固定偏移
    # 此处为了演示，我们使用图像中心 (320,240) 对应的机械臂坐标
    center_pixel = (320, 240)
    place_x, place_y = pixel_to_robot(center_pixel[0], center_pixel[1])
    place_x += OFFSET_X
    place_y += OFFSET_Y
    log_message(f"放置目标（图像中心）: X={place_x:.1f}, Y={place_y:.1f}")

    try:
        check_workspace(place_x, place_y, PLACE_Z)
    except ValueError as e:
        log_message(f"❌ 放置点超出: {e}")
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

    log_message("✅ 放置完成")
    return True

def go_home():
    global robot
    log_message("返回初始位...")
    current_pos = robot.get_actual_tcp_position()[1]
    lift_z = max(current_pos[2], HOME_POSE[2]) + 50
    ensure_ok("lift_home", robot.linear_move([0, 0, lift_z - current_pos[2], 0, 0, 0], 1, True, MOVE_SPEED_Z))
    ensure_ok("move_home", robot.linear_move(HOME_POSE, 0, True, MOVE_SPEED_XY))
    log_message("已回到初始位。")

def emergency_stop():
    global robot, gripper
    log_message("紧急停止！")
    robot.motion_abort()
    gripper.open_default()

# ---------- 语音回调 ----------
def voice_callback(command):
    log_message(f"\n🔊 语音指令: {command}")
    if command == "grasp":
        perform_grasp()
    elif command == "place":
        perform_place()
    elif command == "home":
        go_home()
    elif command == "stop":
        emergency_stop()

# ---------- 相机采集线程 ----------
def camera_capture():
    global pipeline, camera_running, latest_frame
    while camera_running:
        try:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if color_frame:
                frame = np.asanyarray(color_frame.get_data())
                with frame_lock:
                    latest_frame = frame
        except Exception as e:
            log_message(f"相机采集异常: {e}")
            time.sleep(0.1)

def generate_video():
    """生成 MJPEG 视频流"""
    global latest_frame
    while True:
        with frame_lock:
            if latest_frame is None:
                continue
            ret, jpeg = cv2.imencode('.jpg', latest_frame)
            if not ret:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        time.sleep(0.03)

# ---------- Flask 应用 ----------
app = Flask(__name__)
CORS(app)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_video(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/grasp', methods=['POST'])
def api_grasp():
    threading.Thread(target=perform_grasp).start()
    return jsonify({"status": "success", "message": "抓取命令已发送"})

@app.route('/api/place', methods=['POST'])
def api_place():
    threading.Thread(target=perform_place).start()
    return jsonify({"status": "success", "message": "放置命令已发送"})

@app.route('/api/home', methods=['POST'])
def api_home():
    threading.Thread(target=go_home).start()
    return jsonify({"status": "success", "message": "回家命令已发送"})

@app.route('/api/stop', methods=['POST'])
def api_stop():
    threading.Thread(target=emergency_stop).start()
    return jsonify({"status": "success", "message": "紧急停止"})

@app.route('/api/logs', methods=['GET'])
def api_logs():
    return jsonify(log_messages[-20:])  # 返回最近20条日志

# ---------- 初始化 ----------
def init_system():
    global robot, gripper, manager, pipeline, model, voice, camera_running
    log_message("正在连接机械臂...")
    manager = RobotPowerManager(ROBOT_IP)
    manager.connect()
    manager.power_on()
    manager.enable()
    robot = manager.robot
    gripper = GripperController(robot, io_type=0)
    log_message("机械臂已就绪！")
    current_pos = robot.get_actual_tcp_position()[1]
    log_message(f"当前位姿: X={current_pos[0]:.1f}, Y={current_pos[1]:.1f}, Z={current_pos[2]:.1f}")

    log_message("正在初始化相机...")
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    try:
        pipeline.start(config)
    except Exception as e:
        log_message(f"❌ 相机启动失败: {e}")
        return
    # 预热
    for i in range(5):
        try:
            pipeline.wait_for_frames(timeout_ms=3000)
            log_message(f"相机预热 {i+1}/5 成功")
        except:
            log_message(f"相机预热 {i+1}/5 超时")
    log_message("✅ 相机已就绪")

    log_message("正在加载YOLO模型...")
    model = YOLO('runs/detect/train/weights/best.pt')
    log_message(f"模型类别映射: {model.names}")

    # 启动相机采集线程
    camera_running = True
    threading.Thread(target=camera_capture, daemon=True).start()

    log_message("正在启动语音识别...")
    voice = VoiceController()
    voice.start_listening(callback=voice_callback)
    log_message("🎤 语音控制已启动！")
    log_message("系统初始化完成，可以使用了。")

if __name__ == '__main__':
    init_system()
    app.run(host='0.0.0.0', port=5000, debug=False)