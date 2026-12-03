
import os
import csv
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

# ==========================================
# 1. KHAI BÁO ĐƯỜNG DẪN VÀ THAM SỐ
# ==========================================

DATASET_DIR = Path(r"D:\Machine_Learning\dataset_split1")

SPLITS = ["train", "test", "valid"]
TARGET_RATIO = {
    "train": 0.70,
    "test": 0.15,
    "valid": 0.15
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# ==========================================
# 2. ĐẾM SỐ LƯỢNG ẢNH
# ==========================================

counts = {split: Counter() for split in SPLITS}
all_images = []
invalid_images = []

for split in SPLITS:
    split_dir = DATASET_DIR / split

    if not split_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy: {split_dir}")

    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue

        for image_path in class_dir.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            counts[split][class_dir.name] += 1
            all_images.append(
                (image_path, split, class_dir.name)
            )

# Tổng số ảnh
total_images = len(all_images)

print("\n========== 1. THỐNG KÊ SỐ LƯỢNG ẢNH ==========")

for split in SPLITS:
    total = sum(counts[split].values())

    print(f"\n{split.upper()}: {total} ảnh")

    for class_name, number in sorted(counts[split].items()):
        print(f"  {class_name}: {number} ảnh")

    print(f"  Tỷ lệ: {total / total_images * 100:.2f}%")

print(f"\nTỔNG SỐ ẢNH: {total_images}")

# ==========================================
# 3. ĐÁNH GIÁ TỶ LỆ CHIA DỮ LIỆU
# ==========================================

print("\n========== 2. SPLIT RATIO ==========")

for split in SPLITS:
    actual = sum(counts[split].values()) / total_images
    target = TARGET_RATIO[split]

    deviation = abs(actual - target) * 100

    print(
        f"{split.upper()}: "
        f"Thực tế = {actual * 100:.2f}% | "
        f"Mục tiêu = {target * 100:.2f}% | "
        f"Sai lệch = {deviation:.2f} điểm %"
    )

# ==========================================
# 4. ĐÁNH GIÁ PHÂN BỐ CÁC LỚP
# ==========================================

print("\n========== 3. CLASS DISTRIBUTION ==========")

all_classes = sorted(
    set(cls for split in SPLITS for cls in counts[split])
)

global_counts = Counter()

for split in SPLITS:
    global_counts.update(counts[split])

for cls in all_classes:
    number = global_counts[cls]
    percentage = number / total_images * 100

    print(
        f"{cls}: {number} ảnh "
        f"({percentage:.2f}%)"
    )

# ==========================================
# 5. IMBALANCE RATIO
# ==========================================

print("\n========== 4. IMBALANCE RATIO ==========")

class_numbers = [global_counts[c] for c in all_classes]

max_count = max(class_numbers)
min_count = min(class_numbers)

imbalance_ratio = max_count / min_count

print(f"Lớp nhiều ảnh nhất: {max_count}")
print(f"Lớp ít ảnh nhất: {min_count}")
print(f"Imbalance Ratio: {imbalance_ratio:.3f}")

if imbalance_ratio <= 1.5:
    print("Đánh giá: Phân bố lớp tương đối cân bằng.")
elif imbalance_ratio <= 2:
    print("Đánh giá: Có sự mất cân bằng nhẹ.")
else:
    print("Đánh giá: Dữ liệu mất cân bằng đáng kể.")

# ==========================================
# 6. KIỂM TRA ẢNH LỖI VÀ ẢNH TRÙNG LẶP
# ==========================================

print("\n========== 5. IMAGE INTEGRITY & DUPLICATES ==========")

hash_groups = defaultdict(list)
valid_count = 0

for image_path, split, cls in all_images:
    try:
        # Kiểm tra ảnh có đọc được không
        with Image.open(image_path) as img:
            img.verify()

        # Tính SHA256 để nhận diện ảnh trùng chính xác
        sha256 = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        hash_groups[sha256].append(
            (image_path, split, cls)
        )

        valid_count += 1

    except Exception as error:
        invalid_images.append(image_path)
        print(f"Ảnh lỗi: {image_path} | {error}")

# Tìm ảnh trùng giữa các tập
duplicate_groups = [
    group for group in hash_groups.values()
    if len(group) > 1
]

cross_split_duplicates = [
    group for group in duplicate_groups
    if len(set(item[1] for item in group)) > 1
]

print(f"\nTổng ảnh kiểm tra: {total_images}")
print(f"Ảnh đọc được: {valid_count}")
print(f"Ảnh bị lỗi: {len(invalid_images)}")
print(f"Nhóm ảnh trùng lặp: {len(duplicate_groups)}")
print(f"Nhóm trùng giữa các tập: {len(cross_split_duplicates)}")

for group in cross_split_duplicates:
    print("\nNhóm ảnh trùng:")
    for path, split, cls in group:
        print(f"  {path} | {split} | {cls}")

# ==========================================
# 7. XUẤT BÁO CÁO CSV
# ==========================================

with open(
    "dataset_evaluation.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Split",
        "Class",
        "Image Count",
        "Percentage"
    ])

    for split in SPLITS:
        split_total = sum(counts[split].values())

        for cls in all_classes:
            number = counts[split][cls]

            percentage = (
                number / split_total * 100
                if split_total else 0
            )

            writer.writerow([
                split,
                cls,
                number,
                round(percentage, 2)
            ])

print("\nĐã xuất báo cáo: dataset_evaluation.csv")
print("\nHOÀN THÀNH ĐÁNH GIÁ BỘ DỮ LIỆU!")
