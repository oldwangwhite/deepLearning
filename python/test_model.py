import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

# 加载你的模型
model = YOLO('runs/detect/train/weights/best.pt')
print("模型类别映射:", model.names)

# 初始化相机
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)
for _ in range(10):
    pipeline.wait_for_frames()

print("按 'q' 退出，按 's' 保存当前帧（含检测框）")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        frame = np.asanyarray(color_frame.get_data())

        # 进行检测（不缩小尺寸，直接用原图）
        results = model(frame, verbose=False)
        annotated = results[0].plot()  # 自带画框

        # 打印检测到的所有物体信息
        boxes = results[0].boxes
        if boxes is not None:
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls_id]
                print(f"检测到: {name} (ID={cls_id}), 置信度: {conf:.2f}")

        cv2.imshow("模型测试", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"test_{timestamp}.jpg", annotated)
            print("已保存")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("结束")