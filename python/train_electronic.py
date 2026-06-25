import os
import shutil
import random
from pathlib import Path
from ultralytics import YOLO

# ================== 配置区域（您可能需要修改） ==================
DATA_DIR = Path("electronic_components")  # 存放图片和标签的文件夹
EPOCHS = 50  # 训练轮数
IMG_SIZE = 640  # 输入图片尺寸
BATCH_SIZE = 8  # 批次大小
# ★★★ 重要：这里的类别名称必须和你标注时输入的名称完全一致 ★★★
CLASS_NAMES = ['a', 'b', 'c','d']  # 按你的实际情况修改


# ===============================================================

def prepare_data():
    """将图片和标签划分成 train/val 集"""
    image_dir = DATA_DIR / "images"
    label_dir = DATA_DIR / "labels"

    # 获取所有图片文件名（不含后缀）
    image_files = []
    for ext in ['*.jpg', '*.png']:
        image_files.extend([f.stem for f in image_dir.glob(ext)])

    if not image_files:
        print("❌ 未找到任何图片文件！请确保图片在 electronic_components/images/ 下。")
        return False

    random.seed(42)
    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    # 创建目标目录
    for split in ['train', 'val']:
        (DATA_DIR / split / 'images').mkdir(parents=True, exist_ok=True)
        (DATA_DIR / split / 'labels').mkdir(parents=True, exist_ok=True)

    # 复制文件
    def copy_files(file_list, split):
        for f in file_list:
            # 图片
            src_img = image_dir / f"{f}.jpg"
            if not src_img.exists():
                src_img = image_dir / f"{f}.png"
            if src_img.exists():
                shutil.copy(src_img, DATA_DIR / split / 'images' / src_img.name)
            # 标签
            src_label = label_dir / f"{f}.txt"
            if src_label.exists():
                shutil.copy(src_label, DATA_DIR / split / 'labels' / f"{f}.txt")
            else:
                print(f"⚠️ 警告：图片 {f} 没有对应的标签文件，已跳过。")

    copy_files(train_files, 'train')
    copy_files(val_files, 'val')

    print(f"✅ 数据划分完成：训练集 {len(train_files)} 张，验证集 {len(val_files)} 张")
    return True


def create_data_yaml():
    """生成 data.yaml 配置文件"""
    yaml_content = f"""
path: {DATA_DIR.absolute()}
train: train/images
val: val/images
nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""
    yaml_path = DATA_DIR / "data.yaml"
    yaml_path.write_text(yaml_content.strip())
    print(f"✅ 配置文件已生成：{yaml_path}")
    return yaml_path


def train_model(yaml_path):
    """使用 YOLO 训练"""
    print("🚀 开始训练...")
    model = YOLO('yolov8n.pt')  # 加载预训练模型
    results = model.train(
        data=str(yaml_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device='cpu',  # 如果有 GPU，改成 '0'
        verbose=True,
        exist_ok=True  # 允许覆盖已有结果
    )
    print("✅ 训练完成！")
    # 输出模型路径
    best_model_path = Path('runs/detect/train/weights/best.pt')
    if best_model_path.exists():
        print(f"🎯 最佳模型已保存到：{best_model_path.absolute()}")
    else:
        print("⚠️ 未找到训练生成的模型文件，请检查训练日志。")
    return results


def main():
    print("=" * 50)
    print("电子元件 YOLO 训练工具")
    print("=" * 50)

    # 1. 检查数据目录
    if not DATA_DIR.exists():
        print(f"❌ 数据目录 {DATA_DIR} 不存在！请先创建该目录并把图片和标签放进去。")
        return

    # 2. 准备数据
    if not prepare_data():
        return

    # 3. 生成配置文件
    yaml_path = create_data_yaml()

    # 4. 训练
    train_model(yaml_path)


if __name__ == "__main__":
    main()