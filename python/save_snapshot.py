import cv2
import pyrealsense2 as rs
import numpy as np
from datetime import datetime
import os

# ========== 项目根目录和 photo 子目录 ==========
PROJECT_ROOT = r"D:\DeepLearning"  # 你的项目根目录
PHOTO_DIR = os.path.join(PROJECT_ROOT, "photo")  # 子目录 photo

# 确保 photo 目录存在
os.makedirs(PHOTO_DIR, exist_ok=True)

# =============================================

print("=== RealSense D435i 截图工具 ===")
print(f"📁 图片将保存到: {PHOTO_DIR}")
print("按 's' 保存当前画面")
print("按 'q' 退出程序")
print("-" * 40)

# 初始化相机
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# 等待相机稳定
for _ in range(10):
    pipeline.wait_for_frames()

try:
    while True:
        # 获取一帧
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # 转为 numpy 数组
        frame = np.asanyarray(color_frame.get_data())

        # 在画面左上角显示提示
        display = frame.copy()
        cv2.putText(display, "Press 's' to save, 'q' to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("RealSense Snapshot", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("已退出")
            break
        elif key == ord('s'):
            # 生成带时间戳的文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"snapshot_{timestamp}.png"
            full_path = os.path.join(PHOTO_DIR, filename)
            cv2.imwrite(full_path, frame)
            print(f"✅ 已保存: {full_path}")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("相机已释放")