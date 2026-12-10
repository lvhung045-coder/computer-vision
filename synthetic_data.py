"""
Bộ sinh dữ liệu mẫu Biển số xe Việt Nam và Bộ ký tự huấn luyện (Synthetic Data Generator).
Cho phép:
  1. Sinh ảnh biển số xe ô tô 1 dòng chuẩn VN (520x110 mm)
  2. Sinh ảnh biển số xe máy 2 dòng chuẩn VN (190x140 mm)
  3. Thêm nhiễu góc nghiêng (Skew), nhiễu ánh sáng, bóng râm
  4. Sinh bộ dataset ký tự 28x28 (0-9, A-Z) với data augmentation để train mô hình CNN / NumPy MLP
  5. Đặt biển số vào khung xe thực tế để kiểm thử khâu phát hiện (Detection)
"""

from typing import List, Tuple, Dict, Any, Optional
import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from src.char_classifier import CHAR_CLASSES

# Danh sách font chữ không chân chuẩn sát biển số ô tô/xe máy Việt Nam
# - Loại bỏ Consolas (số '1' có chân đế ngang dễ nhầm với số '2' nén ngang)
# - Loại bỏ Impact & Bahnschrift (nét '4' hở đỉnh / nét quá dày gây lệch miền với biển thật)
FONT_CANDIDATES = [
    "arialbd.ttf",   # Arial Bold
    "arial.ttf",     # Arial
    "tahomabd.ttf",  # Tahoma Bold
    "tahoma.ttf",    # Tahoma
    "framd.ttf",     # Franklin Gothic Medium (font hẹp biển xe máy)
    "calibrib.ttf",  # Calibri Bold
    "calibri.ttf",   # Calibri Regular
    "segoeuib.ttf",  # Segoe UI Bold
    "segoeui.ttf"    # Segoe UI Regular
]

_LOADED_FONTS = {}

def get_available_font(size: int, font_name: str = None) -> ImageFont.FreeTypeFont:
    """Tải font có sẵn trên hệ thống Windows với bộ nhớ cache (hỗ trợ biến thể 'font.ttf#Variation')."""
    candidates = [font_name] if font_name else FONT_CANDIDATES
    for fn in candidates:
        if not fn:
            continue
        key = (fn, size)
        if key in _LOADED_FONTS:
            return _LOADED_FONTS[key]
        try:
            if "#" in fn:
                base_fn, var_name = fn.split("#", 1)
                f = ImageFont.truetype(base_fn, size)
                if hasattr(f, "set_variation_by_name"):
                    f.set_variation_by_name(var_name)
            else:
                f = ImageFont.truetype(fn, size)
            _LOADED_FONTS[key] = f
            return f
        except Exception:
            continue
    return ImageFont.load_default()


def load_real_character_dataset(
    base_dir: str = "vietnam license plate 2.v2i.yolov8",
    splits: Optional[List[str]] = None,
    augment_minority: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Trích xuất các ký tự thật từ tập nhãn Roboflow YOLOv8.
    Dataset có 22 lớp: 0-9 là chữ số, 10-19 là chữ cái A-X, 20-21 là biển số.
    
    Args:
        base_dir: Thư mục chứa dataset Roboflow
        splits: Danh sách split cần load, mặc định ['train']
        augment_minority: Nếu True, tăng cường thêm biến thể cho các chữ cái ít mẫu (B, C, D, E, F, G, H, L, X)
    """
    from src.binarization import otsu_threshold
    from src.preprocessing import bilinear_resize, area_resize
    from src.morphology import dilation, erosion
    
    if splits is None:
        splits = ['train']
        
    ROBO_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L', 'X']
    
    X_real = []
    y_real = []
    
    for split in splits:
        img_dir = os.path.join(base_dir, split, 'images')
        lbl_dir = os.path.join(base_dir, split, 'labels')
        if not os.path.exists(lbl_dir):
            continue
            
        for lf in os.listdir(lbl_dir):
            if not lf.endswith('.txt'):
                continue
            img_path = os.path.join(img_dir, lf.replace('.txt', '.jpg'))
            if not os.path.exists(img_path):
                continue
                
            try:
                with open(os.path.join(lbl_dir, lf)) as fp:
                    lines = [l.strip().split() for l in fp if l.strip()]
            except Exception:
                continue
                
            char_lines = [l for l in lines if int(l[0]) < 20]
            if not char_lines:
                continue
                
            try:
                img = Image.open(img_path).convert('L')
                w, h = img.size
                img_arr = np.array(img)
            except Exception:
                continue
                
            for l in char_lines:
                cid = int(l[0])
                cname = ROBO_CLASSES[cid]
                if cname not in CHAR_CLASSES:
                    continue
                target_idx = CHAR_CLASSES.index(cname)
                
                xc, yc, bw, bh = [float(v) for v in l[1:5]]
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))
                
                if x2 - x1 < 4 or y2 - y1 < 8:
                    continue
                    
                crop = img_arr[y1:y2, x1:x2]
                _, bin_crop = otsu_threshold(crop, invert=True)
                if np.mean(bin_crop > 0) > 0.55:
                    bin_crop = (255 - bin_crop).astype(np.uint8)
                    
                fg_y, fg_x = np.nonzero(bin_crop > 50)
                if len(fg_y) == 0:
                    continue
                cy1, cy2 = np.min(fg_y), np.max(fg_y) + 1
                cx1, cx2 = np.min(fg_x), np.max(fg_x) + 1
                char_crop = bin_crop[cy1:cy2, cx1:cx2]
                
                ch, cw = char_crop.shape
                target_h = 20
                scale = target_h / float(max(ch, 1))
                new_w = max(1, min(24, int(round(cw * scale))))
                
                if scale < 1.0:
                    resized = area_resize(char_crop, target_h, new_w)
                else:
                    resized = bilinear_resize(char_crop, target_h, new_w)
                    
                sq = np.zeros((28, 28), dtype=np.uint8)
                top = (28 - target_h) // 2
                left = (28 - new_w) // 2
                sq[top:top + target_h, left:left + new_w] = resized
                
                X_real.append(sq)
                y_real.append(target_idx)
                
                # Data Augmentation cho các lớp ít mẫu thật (chữ cái A..X)
                if augment_minority and (cid >= 10 or cid in [6, 9]):
                    # 1. Dịch chuyển nhẹ sang trái/phải 1 pixel
                    for dx in [-1, 1]:
                        if 1 <= left + dx <= 28 - new_w - 1:
                            sq_shift = np.zeros((28, 28), dtype=np.uint8)
                            sq_shift[top:top + target_h, left + dx:left + dx + new_w] = resized
                            X_real.append(sq_shift)
                            y_real.append(target_idx)
                    # 2. Dịch chuyển nhẹ lên/xuống 1 pixel
                    for dy in [-1, 1]:
                        if 1 <= top + dy <= 28 - target_h - 1:
                            sq_vshift = np.zeros((28, 28), dtype=np.uint8)
                            sq_vshift[top + dy:top + dy + target_h, left:left + new_w] = resized
                            X_real.append(sq_vshift)
                            y_real.append(target_idx)
                    # 3. Giãn nét nhẹ (dilation)
                    dil = dilation(resized)
                    sq_dil = np.zeros((28, 28), dtype=np.uint8)
                    sq_dil[top:top + target_h, left:left + new_w] = dil
                    X_real.append(sq_dil)
                    y_real.append(target_idx)
                
    if len(X_real) == 0 and os.path.exists("Vietnamese License Plate.v8-train6.yolov8/train/images") and os.path.exists("models/plate_char_numpy.npz") and 'train' in splits:
        # Khai thác ký tự thực tế độ tin cậy cao (Self-Training / Pseudo-Labeling) từ tập train/
        # của bộ Vietnamese License Plate.v8-train6.yolov8 (tuyệt đối KHÔNG đụng tới tập test/)
        from src.char_classifier import CharacterRecognizer
        from src.plate_deskew import deskew_plate
        from src.segmentation import segment_plate_characters
        from src.rule_postprocess import correct_plate_string

        teacher = CharacterRecognizer(model_type="numpy", weights_path="models/plate_char_numpy.npz")
        img_dir = os.path.join("Vietnamese License Plate.v8-train6.yolov8", "train", "images")
        lbl_dir = os.path.join("Vietnamese License Plate.v8-train6.yolov8", "train", "labels")
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            lbl_path = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
            if not os.path.exists(lbl_path):
                continue
            try:
                with open(lbl_path) as fp:
                    lines = [l.strip().split() for l in fp if l.strip()]
                if not lines:
                    continue
                img_arr = np.array(Image.open(os.path.join(img_dir, fname)).convert("RGB"))
            except Exception:
                continue

            H, W = img_arr.shape[:2]
            for l in lines:
                if len(l) < 5:
                    continue
                xc, yc, bw, bh = [float(v) for v in l[1:5]]
                x1 = max(0, int((xc - bw / 2.0 - 0.04 * bw) * W))
                y1 = max(0, int((yc - bh / 2.0 - 0.05 * bh) * H))
                x2 = min(W, int((xc + bw / 2.0 + 0.04 * bw) * W))
                y2 = min(H, int((yc + bh / 2.0 + 0.05 * bh) * H))
                crop = img_arr[y1:y2, x1:x2]
                if crop.shape[0] < 24 or crop.shape[1] < 36:
                    continue
                if crop.shape[0] > 180 or crop.shape[1] > 500:
                    s = 135.0 / float(crop.shape[0])
                    crop = area_resize(crop, 135, max(40, int(round(crop.shape[1] * s))))
                st, _ = deskew_plate(crop)
                seg = segment_plate_characters(st)
                cimgs = seg.get("char_images", [])
                if not (7 <= len(cimgs) <= 9):
                    continue
                _, topk = teacher.predict_batch_probs(cimgs, top_k=3)
                raw = [c[0][0] for c in topk]
                confs = [c[0][1] for c in topk]
                rr = correct_plate_string(
                    raw,
                    layout=seg["layout"],
                    top_k_candidates=topk,
                    confidences=confs,
                    line1_count=seg.get("line1_count")
                )
                if rr["is_reliable"] and rr["mutation_count"] == 0:
                    for ch_img, ch, cf in zip(cimgs, raw, confs):
                        if cf >= 0.85 and ch in CHAR_CLASSES:
                            t_idx = CHAR_CLASSES.index(ch)
                            X_real.append(ch_img)
                            y_real.append(t_idx)
                            # Tăng cường dịch nhẹ 1px cho chữ cái thật ít mẫu
                            if augment_minority and ch.isalpha():
                                for dx in [-1, 1]:
                                    shifted = np.roll(ch_img, dx, axis=1)
                                    X_real.append(shifted)
                                    y_real.append(t_idx)

    if len(X_real) == 0:
        return np.zeros((0, 28, 28), dtype=np.uint8), np.zeros(0, dtype=np.int64)
        
    return np.array(X_real, dtype=np.uint8), np.array(y_real, dtype=np.int64)


# =====================================================================
# 1. SINH TẬP DỮ LIỆU KÝ TỰ 28x28 ĐỂ HUẤN LUYỆN
# =====================================================================
def _render_augmented_char(
    ch: str,
    rng: random.Random,
    np_rng: np.random.Generator,
    area_resize_fn,
    bilinear_resize_fn,
    erosion_fn,
    dilation_fn
) -> Optional[np.ndarray]:
    """
    Sinh 1 mẫu ký tự 28x28 khớp sát đầu ra `extract_and_normalize_char` của pipeline:
      - Font chữ không chân chuẩn (Arial, Tahoma, Franklin Gothic, Calibri, Segoe UI)
      - Xoay nhẹ (-9°..+9°)
      - Nén ngang vừa phải (0.65..0.88x trên 30% mẫu) mô phỏng biển xe máy & góc chụp chéo
      - Căn giữa chuẩn 28x28 (chiều cao 20px) bằng area_resize/bilinear_resize
    """
    font_sizes = [20, 22, 24]
    chosen_font_name = rng.choice(FONT_CANDIDATES)
    f_size = rng.choice(font_sizes)
    font = get_available_font(f_size, chosen_font_name)

    canvas_sz = 44
    img = Image.new("L", (canvas_sz, canvas_sz), color=0)
    draw = ImageDraw.Draw(img)

    bbox = draw.textbbox((0, 0), ch, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    x = (canvas_sz - text_w) // 2 + rng.randint(-1, 1) - bbox[0]
    y = (canvas_sz - text_h) // 2 + rng.randint(-1, 1) - bbox[1]
    draw.text((x, y), ch, font=font, fill=255)

    # 1. Xoay nhẹ (-9 đến +9 độ)
    rot_angle = rng.uniform(-9.0, 9.0)
    img = img.rotate(rot_angle, resample=Image.Resampling.BILINEAR, fillcolor=0)

    # 2. Mô phỏng vật lý quy trình chụp ảnh -> mờ/độ phân giải thấp -> nhị phân hóa (50% mẫu)
    # giúp mô hình học đúng phân bố thực tế của ký tự sau bước `extract_and_normalize_char`
    use_lowres_bin = (rng.random() < 0.50)
    if use_lowres_bin:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.0)))

    # Cắt sát biên chữ thực tế
    arr = np.array(img)
    fg_y, fg_x = np.nonzero(arr > 50)
    if len(fg_y) == 0:
        return None
    cy1, cy2 = np.min(fg_y), np.max(fg_y) + 1
    cx1, cx2 = np.min(fg_x), np.max(fg_x) + 1
    char_crop = arr[cy1:cy2, cx1:cx2]

    if use_lowres_bin:
        # Hạ phân giải tạm về kích thước biển thật từ xa (11..18 px) rồi nhị phân hóa
        ch_h0, ch_w0 = char_crop.shape
        low_h = rng.randint(11, 18)
        low_w = max(2, int(round(ch_w0 * (low_h / float(max(ch_h0, 1))))))
        low = area_resize_fn(char_crop, low_h, low_w)
        thr = rng.randint(95, 155)
        char_crop = np.where(low >= thr, 255, 0).astype(np.uint8)
        fg_y2, fg_x2 = np.nonzero(char_crop > 50)
        if len(fg_y2) == 0:
            return None
        char_crop = char_crop[np.min(fg_y2):np.max(fg_y2) + 1, np.min(fg_x2):np.max(fg_x2) + 1]

    # 3. Chuẩn hóa chiều cao 20px, bổ sung nén ngang vừa phải (30% mẫu) cho biển xe máy & góc chéo
    ch_h, ch_w = char_crop.shape
    target_h = 20
    scale = target_h / float(max(ch_h, 1))
    if ch == '1':
        scale_x = rng.uniform(0.85, 1.05)
    elif ch == 'O':
        scale_x = rng.uniform(1.02, 1.15)
    else:
        scale_x = rng.uniform(0.65, 0.88) if rng.random() < 0.30 else 1.0
    new_w = max(2, min(24, int(round(ch_w * scale * scale_x))))

    if scale * scale_x < 1.0:
        resized = area_resize_fn(char_crop, target_h, new_w)
    else:
        resized = bilinear_resize_fn(char_crop, target_h, new_w)

    sq = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - target_h) // 2
    left = (28 - new_w) // 2
    sq[top:top + target_h, left:left + new_w] = resized

    # 4. Chỉ thêm nhiễu nhẹ trên 25% mẫu (giữ 75% nền đen sạch = 0 đúng như đầu ra thực tế của segmentation)
    if (not use_lowres_bin) and rng.random() < 0.25:
        noise = np_rng.normal(0, 8, (28, 28))
        sq = np.clip(sq.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return sq


def generate_character_dataset(
    samples_per_class: int = 240,
    test_per_class: int = 50,
    target_size: Tuple[int, int] = (28, 28),
    include_real_data: bool = True,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tạo bộ dữ liệu ký tự 28x28 tách biệt hoàn toàn Train / Test (chống rò rỉ dữ liệu):
      - Đa dạng font DIN Condensed (Bahnschrift Condensed/SemiCondensed), Franklin Gothic, Arial, Tahoma, Segoe UI...
      - Tăng cường nén ngang (horizontal squeeze 0.48-0.85x), shear, xoay, nhị phân hóa & co/giãn nét
      - Tách riêng RNG sinh tập Train và tập Test độc lập; gộp thêm ký tự thật nếu có thư mục Roboflow
    
    Returns:
        (X_train, y_train, X_test, y_test)
        X: shape (N, 28, 28) uint8 [0, 255], chữ trắng (255) trên nền đen (0)
        y: shape (N,) int nhãn lớp từ 0 đến 35
    """
    from src.preprocessing import area_resize, bilinear_resize
    from src.morphology import erosion, dilation

    train_rng = random.Random(seed)
    train_np_rng = np.random.default_rng(seed)
    test_rng = random.Random(seed + 10007)
    test_np_rng = np.random.default_rng(seed + 10007)

    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []

    BANNED_VN = {'I', 'J', 'O', 'Q', 'W'}
    for cls_idx, ch in enumerate(CHAR_CLASSES):
        # Phân bổ trọng số sát tần suất xuất hiện thực tế trên biển số VN:
        # Chữ số (0-9) chiếm ~85% ký tự biển -> ưu tiên 1.35x mẫu;
        # 5 chữ cái không dùng trên biển dân sự VN (I, J, O, Q, W) -> giữ mức tối thiểu để tránh cướp nhãn của 0, 1, H
        if ch.isdigit():
            n_tr = int(round(samples_per_class * 1.35))
        elif ch in BANNED_VN:
            n_tr = max(80, int(round(samples_per_class * 0.45)))
        else:
            n_tr = samples_per_class

        # Sinh tập Train độc lập
        count = 0
        while count < n_tr:
            sq = _render_augmented_char(ch, train_rng, train_np_rng, area_resize, bilinear_resize, erosion, dilation)
            if sq is not None:
                X_train_list.append(sq)
                y_train_list.append(cls_idx)
                count += 1

        # Sinh tập Test hoàn toàn độc lập (không trùng mẫu hay bản tăng cường của Train)
        t_count = 0
        while t_count < test_per_class:
            sq = _render_augmented_char(ch, test_rng, test_np_rng, area_resize, bilinear_resize, erosion, dilation)
            if sq is not None:
                X_test_list.append(sq)
                y_test_list.append(cls_idx)
                t_count += 1

    # Bổ sung dữ liệu ký tự thật từ Roboflow nếu có (chỉ gộp vào Train, giữ Test độc lập)
    if include_real_data:
        try:
            X_r, y_r = load_real_character_dataset()
            if len(X_r) > 0:
                print(f"-> Đã gộp thêm {len(X_r)} ký tự thực tế vào tập Train từ dataset Roboflow!")
                X_train_list.extend(list(X_r))
                y_train_list.extend(list(y_r))
        except Exception as e:
            print(f"Lưu ý: Không load được dữ liệu ký tự thật ({e}), dùng dữ liệu sinh.")

    X_train = np.array(X_train_list, dtype=np.uint8)
    y_train = np.array(y_train_list, dtype=np.int64)
    X_test = np.array(X_test_list, dtype=np.uint8)
    y_test = np.array(y_test_list, dtype=np.int64)

    # Xáo trộn độc lập từng tập
    tr_perm = train_np_rng.permutation(len(X_train))
    te_perm = test_np_rng.permutation(len(X_test))

    return X_train[tr_perm], y_train[tr_perm], X_test[te_perm], y_test[te_perm]


# =====================================================================
# 2. SINH ẢNH BIỂN SỐ XE VIỆT NAM (1 DÒNG VÀ 2 DÒNG)
# =====================================================================
def generate_synthetic_plate_image(
    plate_text: str,
    layout: str = "1_line",
    skew_angle: float = 0.0,
    add_noise: bool = True
) -> Image.Image:
    """
    Sinh ảnh biển số xe giả lập theo đúng phong cách Việt Nam:
      - Biển 1 dòng: ví dụ "30A-123.45"
      - Biển 2 dòng: ví dụ "29-E1\n123.45"
      - Nền trắng, viền đen bo góc, ốc vít góc, cờ/chấm phân cách
    """
    if layout == "1_line":
        # Chuẩn kích thước ~ 460 x 110 px
        pw, ph = 460, 110
        img = Image.new("RGB", (pw, ph), color=(250, 250, 250))
        draw = ImageDraw.Draw(img)
        
        # Vẽ viền đen bo góc
        draw.rounded_rectangle([4, 4, pw - 5, ph - 5], radius=8, outline=(20, 20, 20), width=3)
        draw.rounded_rectangle([8, 8, pw - 9, ph - 9], radius=6, outline=(60, 60, 60), width=1)
        
        # Ốc vít ở 2 góc trên
        for sx, sy in [(25, 20), (pw - 25, 20)]:
            draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(160, 160, 160), outline=(80, 80, 80))
            
        font = get_available_font(52)
        # Bỏ dấu gạch ngang/chấm khi render chữ biển số
        display_text = plate_text.replace("-", " ").replace(".", " ")
        bbox = draw.textbbox((0, 0), display_text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        
        tx = (pw - tw) // 2
        ty = (ph - th) // 2 - bbox[1]
        draw.text((tx, ty), display_text, font=font, fill=(15, 15, 15))
        
    else:
        # Biển 2 dòng: kích thước ~ 240 x 180 px
        pw, ph = 240, 180
        img = Image.new("RGB", (pw, ph), color=(250, 250, 250))
        draw = ImageDraw.Draw(img)
        
        draw.rounded_rectangle([4, 4, pw - 5, ph - 5], radius=10, outline=(20, 20, 20), width=3)
        draw.rounded_rectangle([7, 7, pw - 8, ph - 8], radius=8, outline=(60, 60, 60), width=1)
        
        # Ốc vít 2 bên
        for sx, sy in [(22, 22), (pw - 22, 22)]:
            draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(160, 160, 160), outline=(80, 80, 80))
            
        lines = plate_text.split("\n")
        line1 = lines[0].replace("-", " ")
        line2 = lines[1].replace(".", " ") if len(lines) > 1 else ""
        
        font1 = get_available_font(46)
        font2 = get_available_font(50)
        
        b1 = draw.textbbox((0, 0), line1, font=font1)
        tw1, th1 = b1[2] - b1[0], b1[3] - b1[1]
        tx1 = (pw - tw1) // 2
        ty1 = 28 - b1[1]
        draw.text((tx1, ty1), line1, font=font1, fill=(15, 15, 15))
        
        b2 = draw.textbbox((0, 0), line2, font=font2)
        tw2, th2 = b2[2] - b2[0], b2[3] - b2[1]
        tx2 = (pw - tw2) // 2
        ty2 = 100 - b2[1]
        draw.text((tx2, ty2), line2, font=font2, fill=(15, 15, 15))
        
    # Xoay nghiêng nếu có
    if abs(skew_angle) > 0.1:
        # Mở rộng để không bị cắt xén
        pad = int(max(pw, ph) * 0.3)
        padded = Image.new("RGB", (pw + pad * 2, ph + pad * 2), color=(220, 220, 220))
        padded.paste(img, (pad, pad))
        rotated = padded.rotate(skew_angle, resample=Image.Resampling.BILINEAR, fillcolor=(220, 220, 220))
        # Crop lại vùng trung tâm
        crop_box = (pad, pad, pad + pw, pad + ph)
        img = rotated.crop(crop_box)
        
    if add_noise:
        # Thêm biến thiên ánh sáng và hạt mờ
        arr = np.array(img, dtype=np.float32)
        # Gradient sáng
        gh, gw = arr.shape[:2]
        grad_y, grad_x = np.indices((gh, gw))
        shading = 1.0 - 0.15 * (grad_x / float(gw)) - 0.1 * (grad_y / float(gh))
        arr = arr * shading[:, :, np.newaxis]
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        
    return img


def create_full_scene_image(
    plate_img: Image.Image,
    canvas_size: Tuple[int, int] = (640, 480)
) -> Tuple[Image.Image, List[int]]:
    """
    Đặt biển số vào ảnh nền mô phỏng đuôi xe (Car / Motorbike bumper scene)
    để kiểm thử toàn bộ khâu Detection và OCR từ đầu đến cuối.
    
    Returns:
        (scene_image, [x1, y1, x2, y2])
    """
    cw, ch = canvas_size
    # Tạo nền xe màu kim loại / sơn xe
    scene = Image.new("RGB", (cw, ch), color=(45, 52, 60))
    draw = ImageDraw.Draw(scene)
    
    # Vẽ vài chi tiết giả lập cản xe, đèn xe
    draw.rectangle([0, ch - 80, cw, ch], fill=(30, 35, 40))
    draw.line([0, ch - 80, cw, ch - 80], fill=(80, 85, 95), width=2)
    # Đèn hậu đỏ ở hai bên
    draw.rounded_rectangle([20, 80, 140, 140], radius=15, fill=(180, 20, 20), outline=(220, 60, 60), width=3)
    draw.rounded_rectangle([cw - 140, 80, cw - 20, 140], radius=15, fill=(180, 20, 20), outline=(220, 60, 60), width=3)
    
    # Đặt biển số vào giữa
    pw, ph = plate_img.size
    px = (cw - pw) // 2 + random.randint(-15, 15)
    py = (ch - ph) // 2 + 30 + random.randint(-10, 10)
    
    # Vẽ hốc biển số màu tối
    draw.rounded_rectangle([px - 10, py - 8, px + pw + 10, py + ph + 8], radius=8, fill=(20, 22, 25))
    
    scene.paste(plate_img, (px, py))
    bbox = [px, py, px + pw, py + ph]
    
    return scene, bbox


def generate_sample_dataset(output_dir: str = "data/samples"):
    """
    Tạo bộ sưu tập ảnh mẫu biển số xe Việt Nam đa dạng để demo và kiểm thử:
      - Ô tô 1 dòng chuẩn (30A-123.45, 51K-987.65, 43B-456.78, 60A-789.01)
      - Xe máy 2 dòng chuẩn (29-E1 123.45, 59-P2 678.90, 75-F1 234.56)
      - Biển nghiêng 5 độ, 8 độ
      - Biển đặt trong khung xe toàn cảnh
    """
    os.makedirs(output_dir, exist_ok=True)
    
    sample_definitions = [
        # 1-line car plates
        {"text": "30A-123.45", "layout": "1_line", "skew": 0.0, "filename": "plate_car_30A12345.jpg"},
        {"text": "51K-987.65", "layout": "1_line", "skew": 0.0, "filename": "plate_car_51K98765.jpg"},
        {"text": "43B-456.78", "layout": "1_line", "skew": 5.5, "filename": "plate_car_skew_43B45678.jpg"},
        {"text": "29A-888.88", "layout": "1_line", "skew": -6.0, "filename": "plate_car_skew_29A88888.jpg"},
        
        # 2-line motorcycle plates
        {"text": "29-E1\n123.45", "layout": "2_line", "skew": 0.0, "filename": "plate_moto_29E1_12345.jpg"},
        {"text": "59-P2\n678.90", "layout": "2_line", "skew": 0.0, "filename": "plate_moto_59P2_67890.jpg"},
        {"text": "75-F1\n234.56", "layout": "2_line", "skew": 4.5, "filename": "plate_moto_skew_75F1_23456.jpg"}
    ]
    
    manifest = []
    
    for item in sample_definitions:
        plate_img = generate_synthetic_plate_image(
            plate_text=item["text"],
            layout=item["layout"],
            skew_angle=item["skew"]
        )
        save_path = os.path.join(output_dir, item["filename"])
        plate_img.save(save_path, quality=95)
        
        # Tạo thêm phiên bản toàn cảnh xe cho 2 mẫu đầu
        clean_text = item["text"].replace("\n", " ").replace("-", "").replace(".", "")
        manifest.append({
            "path": save_path,
            "ground_truth": clean_text,
            "formatted": item["text"].replace("\n", " "),
            "layout": item["layout"],
            "skew": item["skew"]
        })
        
    # Tạo 2 ảnh toàn cảnh xe
    scene_defs = [
        {"text": "30A-123.45", "layout": "1_line", "filename": "car_scene_30A12345.jpg"},
        {"text": "29-E1\n123.45", "layout": "2_line", "filename": "moto_scene_29E1.jpg"}
    ]
    for s in scene_defs:
        p_img = generate_synthetic_plate_image(s["text"], s["layout"], skew_angle=0.0)
        scene_img, bbox = create_full_scene_image(p_img, (640, 480))
        sc_path = os.path.join(output_dir, s["filename"])
        scene_img.save(sc_path, quality=95)
        
    print(f"[THÀNH CÔNG] Đã sinh {len(sample_definitions) + len(scene_defs)} ảnh mẫu vào thư mục: {output_dir}")
    return manifest


if __name__ == "__main__":
    generate_sample_dataset()
