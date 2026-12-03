import base64
import io
import os
import threading

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage as ndi
from tensorflow import keras

try:  # OpenCV chỉ dùng để khử nhiễu chất lượng cao; không có thì dùng bản dự phòng
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# =========================
# CẤU HÌNH
# =========================
MODEL_PATH = "weather_svm_resnet.keras"
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Cloudy", "Foggy", "Rainy", "Shine", "Sunrise"]
MEDIAN_KERNEL = 3  # số lẻ: 3, 5, 7...; đặt 0 để tắt lọc median

# --- Kích thước ảnh làm việc ---
WORK_MAX_SIDE = 1024  # ảnh lớn hơn sẽ được thu nhỏ (cạnh dài nhất) trước khi xử lý

# --- Kiểm tra chất lượng ảnh (độ nhiễu) ---
NOISE_SIGMA_THR = 2.0    # σ nhiễu ước lượng > ngưỡng này -> ảnh bị nhiễu -> khử nhiễu
                         # (chỉnh số này sau khi xem σ hiển thị trên giao diện)

# --- Độ tự tin ---
CONF_TEMPERATURE = 1.0   # chỉ dùng khi đầu ra model KHÔNG phải xác suất (vd. điểm SVM)
CONF_HIGH = 70.0         # >= 70%: tin cậy cao
CONF_MID = 50.0          # 50-70%: trung bình, dưới 50%: thấp

# --- ROI tự động (vùng trời) ---
USE_ROI = True           # False để phân tích toàn bộ ảnh
ROI_WORK_WIDTH = 256     # độ rộng ảnh thu nhỏ dùng để dò vùng trời (cho nhanh)
ROI_MIN_RATIO = 0.15     # vùng trời nhỏ hơn 15% diện tích ảnh -> dùng cả ảnh
ROI_MAX_ASPECT = 2.0     # tỉ lệ rộng/cao tối đa của ROI (tránh méo khi resize)
ROI_PAD = 0.02           # nới biên ROI thêm 2% mỗi phía
ROI_TEXTURE_THR = 8.0    # ngưỡng độ nhiễu cục bộ: nhỏ hơn -> coi là vùng trơn

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB

model_lock = threading.Lock()


# =========================
# TẢI MODEL
# =========================
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Không tìm thấy file model: {MODEL_PATH}")
    return keras.models.load_model(MODEL_PATH, compile=False)


model = load_model()


# =========================
# ĐỌC ẢNH + KIỂM TRA CHẤT LƯỢNG + KHỬ NHIỄU
# =========================
def read_uploaded_image():
    file = request.files.get("image")
    if file is None or file.filename == "":
        raise ValueError("Chưa có ảnh nào được tải lên.")
    image = Image.open(file.stream)
    image = ImageOps.exif_transpose(image)  # xoay đúng chiều ảnh chụp từ điện thoại
    return image.convert("RGB")


def limit_size(pil_image, max_side=WORK_MAX_SIDE):
    """Thu nhỏ ảnh quá lớn để xử lý nhanh; giữ nguyên nếu đã nhỏ."""
    if max(pil_image.size) <= max_side:
        return pil_image
    resized = pil_image.copy()
    resized.thumbnail((max_side, max_side), Image.LANCZOS)
    return resized


def estimate_noise_sigma(pil_image):
    """
    Ước lượng độ lệch chuẩn của nhiễu (thang 0-255) bằng phương pháp Immerkaer,
    dùng median thay cho trung bình để không bị chi tiết thật (lá cây, nhà cửa)
    làm sai lệch.
    """
    gray = np.asarray(pil_image.convert("L"), dtype=np.float32)
    if min(gray.shape) < 8:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    response = ndi.convolve(gray, kernel, mode="nearest")[1:-1, 1:-1]
    return float(np.median(np.abs(response)) / (0.6745 * 6.0))


def denoise_image(pil_image, sigma):
    """Khử nhiễu ảnh màu; độ mạnh tăng theo mức nhiễu ước lượng."""
    rgb = np.asarray(pil_image.convert("RGB"))

    if cv2 is not None:
        strength = float(np.clip(sigma * 3.0, 6.0, 18.0))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
        return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

    # Dự phòng khi không có OpenCV: median theo từng kênh + làm mờ nhẹ
    size = 5 if sigma > 4.0 else 3
    out = np.stack(
        [ndi.median_filter(rgb[..., c], size=size) for c in range(3)], axis=-1
    ).astype(np.float32)
    out = ndi.gaussian_filter(out, sigma=(0.8, 0.8, 0))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


# =========================
# TỰ ĐỘNG PHÂN VÙNG ROI (VÙNG TRỜI)
# =========================
def _fix_aspect(box, width, height, max_ratio):
    """Nới ROI để tỉ lệ rộng/cao không vượt quá max_ratio."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0

    if bw / bh > max_ratio:
        # Quá bẹt: nới chiều cao, ưu tiên xuống dưới (trời nằm phía trên)
        new_h = min(height, bw / max_ratio)
        y1 = y1 + (new_h - bh)
        if y1 > height:
            y0 -= y1 - height
            y1 = height
        y0 = max(0.0, y0)
    elif bh / bw > max_ratio:
        # Quá cao: nới chiều rộng, căn giữa
        new_w = min(width, bh / max_ratio)
        cx = (x0 + x1) / 2
        x0, x1 = cx - new_w / 2, cx + new_w / 2
        if x0 < 0:
            x1 -= x0
            x0 = 0.0
        if x1 > width:
            x0 -= x1 - width
            x1 = float(width)
        x0 = max(0.0, x0)

    return x0, y0, x1, y1


def detect_sky_roi(pil_image):
    """
    Dò vùng trời bằng xử lý ảnh cổ điển.
    Trả về (x0, y0, x1, y1) theo toạ độ ảnh gốc, hoặc None nếu không tìm
    thấy vùng trời đủ lớn (khi đó phân tích toàn bộ ảnh).
    """
    W, H = pil_image.size
    w = ROI_WORK_WIDTH
    h = max(1, int(round(H * w / W)))

    small = pil_image.convert("RGB").resize((w, h), Image.BILINEAR)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = np.asarray(small.convert("L"), dtype=np.float32)

    # Độ trơn cục bộ: trời ít chi tiết hơn nhà cửa, cây cối
    gy, gx = np.gradient(ndi.gaussian_filter(gray, 1.0))
    texture = ndi.uniform_filter(np.hypot(gx, gy), size=7)
    smooth = texture < ROI_TEXTURE_THR

    # Màu của trời (PIL HSV: hue 0-255)
    blue = (hue > 120) & (hue < 185) & (sat > 35) & (val > 90)
    gray_white = (sat < 60) & (val > 70)  # mây trắng/xám, trời u ám
    warm = ((hue < 30) | (hue > 225)) & (sat > 40) & (val > 120)  # bình minh

    candidate = (blue | gray_white | warm) & smooth

    # Đệm biên bằng chính giá trị mép để morphology không "ăn" mất hàng pixel
    # sát mép trên ảnh (cần dùng để xác định vùng trời chạm mép trên)
    pad = 6
    candidate = np.pad(candidate, pad, mode="edge")
    candidate = ndi.binary_opening(candidate, structure=np.ones((3, 3)), iterations=2)
    candidate = ndi.binary_closing(candidate, structure=np.ones((5, 5)), iterations=2)
    candidate = candidate[pad:-pad, pad:-pad]

    # Giữ các vùng chạm mép trên ảnh
    labels, count = ndi.label(candidate)
    if count == 0:
        return None
    top_labels = np.unique(labels[:2, :])
    top_labels = top_labels[top_labels > 0]
    if len(top_labels) == 0:
        return None

    sky = np.isin(labels, top_labels)
    if sky.sum() / float(w * h) < ROI_MIN_RATIO:
        return None

    ys, xs = np.nonzero(sky)
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = float(ys.min()), np.percentile(ys, 99)

    # Đổi sang toạ độ ảnh gốc
    box = [
        x0 / w * W,
        y0 / h * H,
        (x1 + 1) / w * W,
        (y1 + 1) / h * H,
    ]

    # ROI gần bằng cả ảnh thì không cần crop
    if (box[2] - box[0]) * (box[3] - box[1]) > 0.9 * W * H:
        return None

    # Nới biên một chút
    px, py = ROI_PAD * W, ROI_PAD * H
    box = [
        max(0.0, box[0] - px),
        max(0.0, box[1] - py),
        min(float(W), box[2] + px),
        min(float(H), box[3] + py),
    ]

    box = _fix_aspect(box, W, H, ROI_MAX_ASPECT)
    box = tuple(int(round(v)) for v in box)

    if box[2] - box[0] < 32 or box[3] - box[1] < 32:
        return None
    return box


def get_analysis_image(pil_image):
    """Trả về (ảnh dùng để phân tích, bbox ROI hoặc None nếu dùng cả ảnh)."""
    if not USE_ROI:
        return pil_image, None

    box = detect_sky_roi(pil_image)
    if box is None:
        return pil_image, None
    return pil_image.crop(box), box


# =========================
# TIỀN XỬ LÝ ẢNH
# =========================
def prepare_image(pil_image):
    image = pil_image.convert("RGB").resize(IMG_SIZE)

    # Lọc nhiễu median (bỏ qua nếu MEDIAN_KERNEL <= 1)
    if MEDIAN_KERNEL and MEDIAN_KERNEL > 1:
        image = image.filter(ImageFilter.MedianFilter(size=MEDIAN_KERNEL))

    image_array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(image_array, axis=0)


def process_upload():
    """
    Toàn bộ bước đầu vào, dùng chung cho /predict và /shap để hai nơi luôn
    nhìn thấy cùng một ảnh:
        đọc ảnh -> thu nhỏ -> đo nhiễu -> (khử nhiễu nếu cần)
        -> dò vùng trời ROI trên ảnh đã xử lý -> cắt ROI -> resize 224x224.
    """
    original = limit_size(read_uploaded_image())

    sigma = estimate_noise_sigma(original)
    noisy = sigma > NOISE_SIGMA_THR
    processed = denoise_image(original, sigma) if noisy else original

    analysis_image, box = get_analysis_image(processed)
    batch = prepare_image(analysis_image)

    return {
        "original": original,    # ảnh người dùng tải lên (đã giới hạn kích thước)
        "processed": processed,  # ảnh sau xử lý (= original nếu ảnh đạt chất lượng)
        "box": box,
        "batch": batch,
        "noisy": noisy,
        "sigma": sigma,
    }


# =========================
# DỰ ĐOÁN + ĐỘ TỰ TIN
# =========================
def scores_to_percent(scores):
    """
    Đổi đầu ra model thành % mức trùng khớp với đặc trưng của từng lớp.
    - Nếu đầu ra đã là xác suất (0-1, tổng = 1): dùng trực tiếp.
    - Nếu là điểm thô (vd. điểm SVM): chuẩn hoá bằng softmax.
    """
    s = np.asarray(scores, dtype=np.float64)
    if np.all(s >= 0) and np.all(s <= 1) and abs(s.sum() - 1.0) < 1e-3:
        p = s
    else:
        z = s * CONF_TEMPERATURE
        z = z - z.max()
        e = np.exp(z)
        p = e / e.sum()
    return p * 100.0


def confidence_level(percent):
    if percent >= CONF_HIGH:
        return "high"
    if percent >= CONF_MID:
        return "medium"
    return "low"


def predict_weather(image_batch):
    with model_lock:
        scores = np.asarray(model.predict(image_batch, verbose=0))

    scores = np.squeeze(scores)

    if scores.ndim != 1:
        raise ValueError(f"Đầu ra model không hợp lệ: {scores.shape}")
    if len(scores) != len(CLASS_NAMES):
        raise ValueError(
            f"Model trả về {len(scores)} điểm số, nhưng có {len(CLASS_NAMES)} lớp."
        )

    percents = scores_to_percent(scores)
    idx = int(np.argmax(percents))
    return CLASS_NAMES[idx], float(percents[idx]), idx, percents


# =========================
# VẼ VÙNG ROI TRỰC TIẾP LÊN ẢNH
# =========================
def roi_preview_base64(image, box):
    """
    Ảnh người dùng tải lên, vùng ngoài ROI được làm tối và ROI có khung xanh.
    Trả về None nếu không tách được vùng trời (phân tích toàn bộ ảnh).
    """
    if box is None:
        return None

    preview = image.copy()
    preview.thumbnail((960, 960))
    pw, ph = preview.size
    sx, sy = pw / image.width, ph / image.height
    x0 = max(0, int(round(box[0] * sx)))
    y0 = max(0, int(round(box[1] * sy)))
    x1 = min(pw, max(x0 + 1, int(round(box[2] * sx))))
    y1 = min(ph, max(y0 + 1, int(round(box[3] * sy))))

    arr = np.asarray(preview, dtype=np.float32)
    outside = np.ones((ph, pw), dtype=bool)
    outside[y0:y1, x0:x1] = False
    arr[outside] *= 0.4
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(37, 99, 235), width=3)
    draw.rectangle([x0 + 3, y0 + 3, x1 - 4, y1 - 4], outline=(255, 255, 255), width=1)

    buffer = io.BytesIO()
    out.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# =========================
# GIẢI THÍCH SHAP
# =========================
def explain_with_shap(image_batch, class_index):
    import shap

    background = np.full(
        (1, IMG_SIZE[0], IMG_SIZE[1], 3), 127.5, dtype=np.float32
    )

    with model_lock:
        explainer = shap.GradientExplainer(model, background)
        shap_values = explainer.shap_values(image_batch, nsamples=8)

    if isinstance(shap_values, list):
        attribution = np.asarray(shap_values[class_index])
    else:
        values = np.asarray(shap_values)

        if values.ndim == 5 and values.shape[-1] == len(CLASS_NAMES):
            # (1, H, W, C, số_lớp)
            attribution = values[0, ..., class_index]
        elif (
            values.ndim == 4
            and values.shape[-1] == len(CLASS_NAMES)
            and values.shape[0] != 1
        ):
            # (H, W, C, số_lớp)
            attribution = values[..., class_index]
        elif values.ndim == 4:
            # (1, H, W, C)
            attribution = values[0]
        else:
            raise ValueError(f"Không nhận diện được định dạng SHAP: {values.shape}")

    attribution = np.squeeze(attribution)

    if attribution.ndim == 3 and attribution.shape[-1] == 3:
        heatmap = np.mean(np.abs(attribution), axis=-1)
    elif attribution.ndim == 2:
        heatmap = np.abs(attribution)
    else:
        raise ValueError(f"Kích thước attribution không hợp lệ: {attribution.shape}")

    return heatmap / (np.max(heatmap) + 1e-8)


def shap_figure_to_base64(image, heatmap, predicted_class, box=None, denoised=False):
    """
    Vẽ SHAP lên `image` (ảnh ĐÃ XỬ LÝ: đã khử nhiễu nếu ảnh gốc bị nhiễu).
    Nếu có ROI, heatmap (tính trên vùng ROI) được đặt lại đúng vị trí; phần
    ngoài ROI để trong suốt. Khung ROI được vẽ ở cả hai ảnh.
    """
    display = image.copy()
    display.thumbnail((640, 640))
    dw, dh = display.size

    if box is None:
        x0, y0, x1, y1 = 0, 0, dw, dh
    else:
        sx, sy = dw / image.width, dh / image.height
        x0 = max(0, int(round(box[0] * sx)))
        y0 = max(0, int(round(box[1] * sy)))
        x1 = min(dw, max(x0 + 1, int(round(box[2] * sx))))
        y1 = min(dh, max(y0 + 1, int(round(box[3] * sy))))

    roi_map = Image.fromarray(heatmap.astype(np.float32), mode="F").resize(
        (x1 - x0, y1 - y0), Image.BILINEAR
    )
    full_map = np.zeros((dh, dw), dtype=np.float32)
    full_map[y0:y1, x0:x1] = np.asarray(roi_map)

    outside = np.ones((dh, dw), dtype=bool)
    outside[y0:y1, x0:x1] = False
    full_map = np.clip(full_map, 0.0, 1.0)

    # Thang màu: vàng nhạt (ảnh hưởng ít nhất) -> cam -> đỏ đậm (ảnh hưởng nhiều nhất).
    # Độ trong suốt tăng theo mức ảnh hưởng: vùng ít ảnh hưởng gần như trong suốt,
    # vùng đỏ đậm hiện rõ nhất. Ngoài ROI hoàn toàn trong suốt.
    cmap = plt.get_cmap("YlOrRd")
    overlay_rgba = cmap(full_map)
    alpha = (full_map ** 0.6) * 0.85
    alpha[outside] = 0.0
    overlay_rgba[..., 3] = alpha

    shown = np.asarray(display, dtype=np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))

    def draw_roi(ax):
        if box is not None:
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                    fill=False, edgecolor="#22d3ee", linewidth=1.8, linestyle="--",
                )
            )

    axes[0].imshow(shown)
    axes[0].set_title("Ảnh đầu vào (đã khử nhiễu)" if denoised else "Ảnh đầu vào")
    axes[0].axis("off")
    draw_roi(axes[0])

    axes[1].imshow(shown)
    axes[1].imshow(overlay_rgba, interpolation="bilinear")
    axes[1].set_title(f"SHAP - {predicted_class}")
    axes[1].axis("off")
    draw_roi(axes[1])

    scalar_map = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    scalar_map.set_array([])
    cbar = fig.colorbar(scalar_map, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Ít ảnh hưởng", "Ảnh hưởng nhiều nhất"])
    cbar.set_label("Mức ảnh hưởng đến dự đoán")

    fig.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# =========================
# ROUTES
# =========================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        ctx = process_upload()
        label, confidence, _, percents = predict_weather(ctx["batch"])

        box = ctx["box"]
        roi_pct = None
        if box is not None:
            w, h = ctx["processed"].size
            roi_pct = round(100.0 * (box[2] - box[0]) * (box[3] - box[1]) / (w * h), 1)

        return jsonify(
            {
                "label": label,
                "confidence": round(confidence, 1),
                "level": confidence_level(confidence),
                "probabilities": {
                    name: round(float(p), 1) for name, p in zip(CLASS_NAMES, percents)
                },
                "noisy": ctx["noisy"],
                "noise_sigma": round(ctx["sigma"], 2),
                "has_roi": box is not None,
                "roi_area_pct": roi_pct,
                "roi_image": roi_preview_base64(ctx["original"], box),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Không thể xử lý ảnh: {exc}"}), 400


@app.route("/shap", methods=["POST"])
def shap_route():
    try:
        ctx = process_upload()
        label, _, idx, _ = predict_weather(ctx["batch"])
        heatmap = explain_with_shap(ctx["batch"], idx)
        # Luôn vẽ lên ẢNH ĐÃ XỬ LÝ: ảnh nhiễu -> ảnh đã khử nhiễu; ảnh đạt -> giữ nguyên
        image_b64 = shap_figure_to_base64(
            ctx["processed"], heatmap, label, ctx["box"], denoised=ctx["noisy"]
        )
        return jsonify({"image": image_b64, "denoised": ctx["noisy"]})
    except Exception as exc:
        return jsonify({"error": f"Không thể tạo giải thích SHAP: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
