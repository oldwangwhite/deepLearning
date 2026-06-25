# get_pixel_coords.py
import cv2
import numpy as np          
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

points = []  # 存储点击的像素坐标

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"像素坐标: ({x}, {y})  已采集 {len(points)} 个点")
        # 在图像上画一个红色圆点标记
        cv2.circle(frame_display, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(frame_display, f"{len(points)}", (x+10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

cv2.namedWindow("标定板")
cv2.setMouseCallback("标定板", mouse_callback)

print("=== 标定点采集工具 ===")
print("左键点击采集像素坐标，采集n个点后按 'q' 退出")
print("按 'p' 打印所有已采集的点，按 'c' 清空所有点")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        frame = np.asanyarray(color_frame.get_data())
        frame_display = frame.copy()  # 用于显示标记

        # 显示已采集的点
        for i, (px, py) in enumerate(points):
            cv2.circle(frame_display, (px, py), 5, (0, 0, 255), -1)
            cv2.putText(frame_display, f"{i+1}", (px+10, py-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.imshow("标定板", frame_display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            print("\n已采集的像素坐标：")
            for i, (x, y) in enumerate(points):
                print(f"点{i+1}: ({x}, {y})")
            print()
        elif key == ord('c'):
            points.clear()
            print("已清空所有点")

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    if points:
        print("\n最终采集的像素坐标：")
        for i, (x, y) in enumerate(points):
            print(f"点{i+1}: ({x}, {y})")
    else:
        print("未采集任何点")