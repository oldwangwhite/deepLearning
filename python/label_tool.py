import cv2
import os
import glob
from pathlib import Path

# ========== 配置 ==========
IMAGE_DIR = "electronic_components/images"
LABEL_DIR = "electronic_components/labels"
CLASS_NAMES = ['a', 'b', 'c']  # 可提前定义，输入时也可自由命名
# =========================

os.makedirs(LABEL_DIR, exist_ok=True)
image_paths = glob.glob(os.path.join(IMAGE_DIR, "*.png")) + glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))
image_paths.sort()

if not image_paths:
    print("❌ 没有找到图片，请先拍照放到 electronic_components/images/ 下。")
    exit()

current_idx = 0
boxes = []          # 当前图片的所有框 (x1,y1,x2,y2,class_name)
img = None
drawing = False
ix, iy, fx, fy = -1, -1, -1, -1

def load_image(idx):
    global img, boxes
    img_path = image_paths[idx]
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ 无法读取图片: {img_path}")
        return False
    # 加载已有标注
    label_path = os.path.join(LABEL_DIR, Path(img_path).stem + ".txt")
    boxes.clear()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, w, h = map(float, parts[1:])
                    h_img, w_img = img.shape[:2]
                    x1 = int((xc - w/2) * w_img)
                    y1 = int((yc - h/2) * h_img)
                    x2 = int((xc + w/2) * w_img)
                    y2 = int((yc + h/2) * h_img)
                    boxes.append((x1, y1, x2, y2, cls_id))
    return True

def save_labels():
    if img is None:
        return
    h, w = img.shape[:2]
    label_path = os.path.join(LABEL_DIR, Path(image_paths[current_idx]).stem + ".txt")
    with open(label_path, 'w') as f:
        for (x1, y1, x2, y2, cls_id) in boxes:
            xc = (x1 + x2) / 2 / w
            yc = (y1 + y2) / 2 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
    print(f"✅ 已保存 {Path(image_paths[current_idx]).name}，共 {len(boxes)} 个框")

def draw_interface(temp_img):
    # 绘制已有的框
    for (x1, y1, x2, y2, cls_id) in boxes:
        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        cv2.rectangle(temp_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(temp_img, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
    # 当前正在画的框
    if drawing:
        cv2.rectangle(temp_img, (ix, iy), (fx, fy), (0, 0, 255), 2)
    return temp_img

def mouse_callback(event, x, y, flags, param):
    global ix, iy, fx, fy, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        fx, fy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            fx, fy = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        if abs(fx - ix) > 10 and abs(fy - iy) > 10:
            print("请在终端输入类别名称（输入空字符串则跳过该框）：", end="")
            class_name = input().strip()
            if class_name:
                if class_name not in CLASS_NAMES:
                    CLASS_NAMES.append(class_name)
                cls_id = CLASS_NAMES.index(class_name)
                x1, y1 = min(ix, fx), min(iy, fy)
                x2, y2 = max(ix, fx), max(iy, fy)
                boxes.append((x1, y1, x2, y2, cls_id))
                print(f"已添加框: {class_name} (ID={cls_id})")
            else:
                print("框已忽略")
        else:
            print("框太小，忽略")

# 初始化
if not load_image(0):
    exit()

cv2.namedWindow("Label Tool")
cv2.setMouseCallback("Label Tool", mouse_callback)

print("=== 简易标注工具 ===")
print(f"共 {len(image_paths)} 张图片")
print("操作流程:")
print("  1. 按住鼠标左键在图片上画一个矩形框住元件")
print("  2. 松开鼠标后，在终端输入该元件的类别名称（如 resistor）")
print("  3. 按回车确认，框就会被记录下来")
print("  4. 继续画下一个框，或按 D 保存并跳转到下一张图片")
print("  5. 按 A 保存并跳转到上一张图片")
print("  6. 按 Q 退出程序")
print(f"当前图片: 1/{len(image_paths)}")

while True:
    temp_img = img.copy()
    temp_img = draw_interface(temp_img)
    cv2.imshow("Label Tool", temp_img)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        save_labels()
        break
    elif key == ord('d'):
        save_labels()
        current_idx = (current_idx + 1) % len(image_paths)
        if not load_image(current_idx):
            break
        print(f"切换到图片 {current_idx+1}/{len(image_paths)}: {Path(image_paths[current_idx]).name}")
    elif key == ord('a'):   # ★ 新增：A键回到上一张
        save_labels()
        current_idx = (current_idx - 1) % len(image_paths)
        if not load_image(current_idx):
            break
        print(f"切换到图片 {current_idx+1}/{len(image_paths)}: {Path(image_paths[current_idx]).name}")

cv2.destroyAllWindows()