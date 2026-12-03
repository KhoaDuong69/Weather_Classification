import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLIT_DIR = Path(r"D:\weather_classification\dataset_split")
REPORT_CSV = Path(r"D:\weather_classification\leakage_pairs.csv")  # nằm ngoài dataset_split
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "valid", "test"]
NEAR_THRESH = 5               # khoảng cách Hamming (trên 64 bit) để coi là gần trùng
SWEEP = [0, 2, 5, 8, 10]      # bảng nhạy theo ngưỡng

# ---------- 1. Đọc danh sách ảnh ----------
rows = []
for s in SPLITS:
    for p in sorted((SPLIT_DIR / s).rglob("*")):
        if p.suffix.lower() in EXTS:
            rows.append({"split": s, "label": p.parent.name, "path": str(p)})
df = pd.DataFrame(rows)

# ---------- 2. Đếm ảnh ----------
print("=" * 60)
print("ĐẾM ẢNH TRONG dataset_split")
print("=" * 60)
counts = df.pivot_table(index="label", columns="split", values="path",
                        aggfunc="count", fill_value=0)[SPLITS]
counts["total"] = counts.sum(axis=1)
counts.loc["TOTAL"] = counts.sum()
print(counts)

total = counts.loc["TOTAL", "total"]
print("\nTỉ lệ mỗi tập:")
for s in SPLITS:
    print(f"  {s:5s}: {counts.loc['TOTAL', s]:4d} ảnh ({counts.loc['TOTAL', s] / total:.1%})")

# ---------- 3. Tính MD5 và perceptual hash ----------
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()

def dhash(path, size=8):
    img = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()          # 64 bit

df["md5"] = df["path"].map(md5)
df["hash"] = df["path"].map(dhash)

def hash_matrix(sub):
    return np.stack(sub["hash"].to_list())

# ---------- 4. Đánh giá leakage ----------
# (tập được đánh giá, các tập tham chiếu): bao nhiêu % ảnh của tập đầu có "bản sao" ở tập sau
PAIRS = [
    ("valid", ["train"]),
    ("test",  ["train"]),
    ("test",  ["valid"]),
    ("test",  ["train", "valid"]),
]

summary, sweep_rows, pair_rows = [], [], []

for eval_name, ref_names in PAIRS:
    E = df[df["split"] == eval_name].reset_index(drop=True)
    R = df[df["split"].isin(ref_names)].reset_index(drop=True)
    label = f"{eval_name} vs {'+'.join(ref_names)}"

    # Exact duplicate: trùng MD5
    exact = E["md5"].isin(set(R["md5"])).to_numpy()

    # Near duplicate: khoảng cách Hamming nhỏ nhất tới ảnh ở tập tham chiếu
    dist = (hash_matrix(E)[:, None, :] != hash_matrix(R)[None, :, :]).sum(-1)
    dmin, nearest = dist.min(1), dist.argmin(1)
    near = (dmin <= NEAR_THRESH) & ~exact           # gần trùng nhưng không phải trùng hệt

    n = len(E)
    summary.append({
        "pair": label, "n_eval": n,
        "exact": int(exact.sum()), "EDR (%)": round(100 * exact.mean(), 2),
        "near": int(near.sum()),   "NDR (%)": round(100 * near.mean(), 2),
        "total leaky (%)": round(100 * (exact | near).mean(), 2),
    })

    sweep_rows.append({"pair": label,
                       **{f"<= {t}": round(100 * ((dmin <= t) & ~exact).mean(), 2) for t in SWEEP}})

    if len(ref_names) == 1:                          # ghi lại từng cặp để kiểm tra bằng mắt
        for i in np.where(exact | near)[0]:
            pair_rows.append({
                "pair": label,
                "type": "exact" if exact[i] else "near",
                "hamming": int(dmin[i]),
                "eval_image": E.loc[i, "path"],
                "matched_image": R.loc[nearest[i], "path"],
                "eval_label": E.loc[i, "label"],
                "matched_label": R.loc[nearest[i], "label"],
            })

print("\n" + "=" * 60)
print(f"LEAKAGE (near-duplicate: Hamming <= {NEAR_THRESH}/64 bit)")
print("=" * 60)
print(pd.DataFrame(summary).to_string(index=False))

print("\nNDR (%) theo các ngưỡng Hamming khác nhau:")
print(pd.DataFrame(sweep_rows).to_string(index=False))

if pair_rows:
    pd.DataFrame(pair_rows).sort_values(["pair", "hamming"]).to_csv(
        REPORT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu danh sách {len(pair_rows)} cặp nghi ngờ tại: {REPORT_CSV}")
else:
    print("\nKhông phát hiện cặp trùng/gần trùng nào.")