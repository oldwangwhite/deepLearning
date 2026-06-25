# calibrate_filtered.py
import cv2
import numpy as np

# ========== 原始15个点（按顺序） ==========
image_points_all = np.array([
    [2, 12],     # 点1  ← 异常，剔除
    [167, 8],    # 点2
    [321, 8],    # 点3
    [480, 10],   # 点4
    [622, 10],   # 点5
    [4, 206],    # 点6  ← 异常，剔除
    [157, 204],  # 点7
    [316, 205],  # 点8
    [478, 200],  # 点9
    [622, 201],  # 点10
    [3, 454],    # 点11 ← 异常，剔除
    [154, 450],  # 点12
    [322, 448],  # 点13
    [477, 448],  # 点14
    [627, 446],  # 点15
], dtype=np.float32)

robot_points_all = np.array([
    [423.7, -32.4],   # 点1
    [528.9, 93.6],    # 点2
    [526.9, -14.6],   # 点3
    [529.0, -119.6],  # 点4
    [524.2, -225.3],  # 点5
    [531.7, -324.8],  # 点6
    [384.3, 98.5],    # 点7
    [388.9, -2.9],    # 点8
    [385.9, -114.6],  # 点9
    [385.8, -220.9],  # 点10
    [393.6, -324.8],  # 点11
    [239.9, 99.2],    # 点12
    [243.4, -7.0],    # 点13
    [238.9, -113.3],  # 点14
    [242.5, -221.5],  # 点15
], dtype=np.float32)

# ========== 剔除索引0, 5, 10（点1, 6, 11） ==========
indices_to_remove = [0, 5, 10]  # 0-based index
keep_indices = [i for i in range(15) if i not in indices_to_remove]

image_points = image_points_all[keep_indices]
robot_points = robot_points_all[keep_indices]

print(f"使用 {len(image_points)} 个点进行标定（剔除了3个异常点）")

# ========== 计算透视变换矩阵 ==========
H, mask = cv2.findHomography(image_points, robot_points, cv2.RANSAC, 5.0)

# 保存新矩阵
np.save("homography_matrix.npy", H)
print("\n✅ 新标定矩阵已保存为 homography_matrix.npy")

# ========== 验证精度 ==========
print("\n=== 标定精度验证（剔除异常后）===")
errors = []
for i, (pix, rob) in enumerate(zip(image_points, robot_points)):
    u, v = pix
    src = np.array([[[u, v]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(src, H)
    x_calc, y_calc = dst[0][0]
    err = np.sqrt((rob[0] - x_calc)**2 + (rob[1] - y_calc)**2)
    errors.append(err)
    status = "✅" if err < 5 else "⚠️"
    print(f"{status} 点{i+1}: 像素({u:.0f},{v:.0f}) → "
          f"计算({x_calc:.1f},{y_calc:.1f}) 实际({rob[0]:.1f},{rob[1]:.1f}) 误差 {err:.1f} mm")

print(f"\n平均误差: {np.mean(errors):.1f} mm")
print(f"最大误差: {np.max(errors):.1f} mm")

if np.mean(errors) < 10:
    print("\n✅ 标定精度良好，可以用于抓取！")
else:
    print("\n⚠️ 仍有较大误差，请检查剩余点是否准确对应。")

# ========== 测试图像中心点 ==========
test_pixel = np.array([[[320, 240]]], dtype=np.float32)
test_robot = cv2.perspectiveTransform(test_pixel, H)
print(f"\n图像中心 (320,240) → 机械臂坐标: ({test_robot[0][0][0]:.1f}, {test_robot[0][0][1]:.1f})")