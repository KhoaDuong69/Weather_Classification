import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split

DATA_DIR = Path(r"D:\weather_classification\dataset")
OUT_DIR  = Path(r"D:\weather_classification\dataset_split")   # thư mục kết quả
RANDOM_STATE = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ["cloudy", "foggy", "rainy", "shine", "sunrise"]

# ---------- 1. Đọc dữ liệu (chỉ lấy ảnh trong 5 thư mục lớp, bỏ qua test.csv) ----------
rows = []
for cls in CLASSES:
    for p in sorted((DATA_DIR / cls).rglob("*")):
        if p.suffix.lower() in EXTS:
            rows.append({"path": str(p), "label": cls})
df = pd.DataFrame(rows)
print(f"Tổng số ảnh: {len(df)}")

def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

def dhash(path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

df["md5"] = df["path"].map(md5)

# ---------- 2. Loại ảnh trùng hệt trước khi chia ----------
n_before = len(df)
df = df.drop_duplicates(subset="md5", keep="first").reset_index(drop=True)
print(f"Đã loại {n_before - len(df)} ảnh trùng hệt")

# ---------- 3. Chia 70 / 15 / 15 có phân tầng ----------
train_df, temp_df = train_test_split(
    df, test_size=0.30, random_state=RANDOM_STATE, stratify=df["label"])
valid_df, test_df = train_test_split(
    temp_df, test_size=0.50, random_state=RANDOM_STATE, stratify=temp_df["label"])
train_df, valid_df, test_df = [d.reset_index(drop=True) for d in (train_df, valid_df, test_df)]
splits = {"train": train_df, "valid": valid_df, "test": test_df}

# ---------- 4. Copy ảnh ra thư mục mới: dataset_split/<tập>/<lớp>/<ảnh> ----------
if OUT_DIR.exists():
    raise SystemExit(f"{OUT_DIR} đã tồn tại. Hãy xóa hoặc đổi tên trước khi chạy lại.")

for split_name, d in splits.items():
    for _, row in d.iterrows():
        src = Path(row["path"])
        dst_dir = OUT_DIR / split_name / row["label"]
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / src.name
        i = 1
        while dst.exists():                      # tránh ghi đè nếu trùng tên file
            dst = dst_dir / f"{src.stem}_{i}{src.suffix}"
            i += 1
        shutil.copy2(src, dst)

print("Đã lưu tại:", OUT_DIR.resolve())

# ---------- 5. Kiểm tra leakage ----------
pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]

print("\n[1] Kích thước các tập")
for name, d in splits.items():
    print(f"  {name:5s}: {len(d):4d} ({len(d)/len(df):.1%})")

print("\n[2] Phân bố lớp")
dist = pd.DataFrame({n: d["label"].value_counts() for n, d in splits.items()}).fillna(0).astype(int)
print(dist)
_, p, _, _ = chi2_contingency(dist.values)
print(f"  Chi-square p-value = {p:.4f} -> "
      f"{'phân bố lớp tương đồng (OK)' if p > 0.05 else 'phân bố lớp LỆCH'}")

print("\n[3] Ảnh trùng đường dẫn giữa các tập (phải = 0)")
for a, b in pairs:
    print(f"  {a}-{b}: {len(set(splits[a]['path']) & set(splits[b]['path']))}")

print("\n[4] Ảnh trùng nội dung MD5 giữa các tập (phải = 0)")
for a, b in pairs:
    print(f"  {a}-{b}: {len(set(splits[a]['md5']) & set(splits[b]['md5']))}")

THRESH = 5
hashes = {n: np.stack([dhash(p) for p in d["path"]]) for n, d in splits.items()}
print(f"\n[5] Cặp ảnh GẦN GIỐNG giữa các tập (Hamming <= {THRESH}/64) (nên = 0)")
for a, b in pairs:
    dm = (hashes[a][:, None, :] != hashes[b][None, :, :]).sum(-1)
    ia, ib = np.where(dm <= THRESH)
    print(f"  {a}-{b}: {len(ia)} cặp")
    for i, j in list(zip(ia, ib))[:3]:
        print(f"      {splits[a]['path'][i]}  <->  {splits[b]['path'][j]}")