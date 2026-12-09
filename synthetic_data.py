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

# Danh sách font chữ phổ biến trên Windows
FONT_CANDIDATES = [
    "arialbd.ttf",   # Arial Bold
    "arial.ttf",     # Arial
    "calibrib.ttf",  # Calibri Bold
    "calibri.ttf",   # Calibri Regular
    "consolab.ttf",  # Consolas Bold
    "segoeuib.ttf",  # Segoe UI Bold
    "segoeui.ttf",   # Segoe UI Regular
    "impact.ttf"     # Impact
]

_LOADED_FONTS = {}

def get_available_font(size: int, font_name: str = None) -> ImageFont.FreeTypeFont:
    """Tải font có sẵn trên hệ thống Windows với bộ nhớ cache."""
    candidates = [font_name] if font_name else FONT_CANDIDATES
    for fn in candidates:
        if not fn: continue
        key = (fn, size)
        if key in _LOADED_FONTS:
            return _LOADED_FONTS[key]
        try:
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
                
    if len(X_real) == 0:
        return np.zeros((0, 28, 28), dtype=np.uint8), np.zeros(0, dtype=np.int64)
        
    return np.array(X_real, dtype=np.uint8), np.array(y_real, dtype=np.int64)
                
    if len(X_real) == 0:
        return np.zeros((0, 28, 28), dtype=np.uint8), np.zeros(0, dtype=np.int64)
        
    return np.array(X_real, dtype=np.uint8), np.array(y_real, dtype=np.int64)


# =====================================================================
# 1. SINH TẬP DỮ LIỆU KÝ TỰ 28x28 ĐỂ HUẤN LUYỆN
# =====================================================================
def generate_character_dataset(
    samples_per_class: int = 100,
    target_size: Tuple[int, int] = (28, 28),
    include_real_data: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tạo bộ dữ liệu ký tự hỗn hợp (Synthetic + Real Dataset) với đa dạng font và biến thể:
      - Đa dạng kiểu font (Arial, Arial Bold, Segoe UI, Calibri, Consolas)
      - Xoay nhẹ (-10 đến +10 độ)
      - Co giãn tỷ lệ & căn giữa chuẩn 28x28 (target_h = 20px)
      - Thêm ký tự thật cắt từ tập ảnh biển số xe thật
    
    Returns:
        (X_train, y_train, X_test, y_test)
        X: shape (N, 28, 28) uint8 [0, 255], chữ trắng (255) trên nền đen (0)
        y: shape (N,) int nhãn lớp từ 0 đến 35
    """
    X_all = []
    y_all = []
    
    font_sizes = [20, 22, 24]
    
    ROBO_CLASSES = {'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L', 'X'}
    from src.preprocessing import area_resize, bilinear_resize
    for cls_idx, ch in enumerate(CHAR_CLASSES):
        n_samples = samples_per_class if ch in ROBO_CLASSES else max(samples_per_class, 220)
        for _ in range(n_samples):
            chosen_font_name = random.choice(FONT_CANDIDATES)
            f_size = random.choice(font_sizes)
            font = get_available_font(f_size, chosen_font_name)
            
            # Tạo ảnh lớn để render và tính toán
            img = Image.new("L", (44, 44), color=0)
            draw = ImageDraw.Draw(img)
            
            bbox = draw.textbbox((0, 0), ch, font=font)
            text_w = max(1, bbox[2] - bbox[0])
            text_h = max(1, bbox[3] - bbox[1])
            
            x = (44 - text_w) // 2 + random.randint(-1, 1) - bbox[0]
            y = (44 - text_h) // 2 + random.randint(-1, 1) - bbox[1]
            
            draw.text((x, y), ch, font=font, fill=255)
            
            # Xoay ngẫu nhiên
            rot_angle = random.uniform(-10.0, 10.0)
            img = img.rotate(rot_angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
            
            # Cắt bounding box thực tế của chữ
            arr = np.array(img)
            fg_y, fg_x = np.nonzero(arr > 50)
            if len(fg_y) == 0:
                continue
            cy1, cy2 = np.min(fg_y), np.max(fg_y) + 1
            cx1, cx2 = np.min(fg_x), np.max(fg_x) + 1
            char_crop = arr[cy1:cy2, cx1:cx2]
            
            # Chuẩn hóa về target_size với chiều cao 20px (chuẩn căn giữa)
            ch_h, ch_w = char_crop.shape
            target_h = 20
            scale = target_h / float(max(ch_h, 1))
            new_w = max(1, min(24, int(round(ch_w * scale))))
            
            if scale < 1.0:
                resized = area_resize(char_crop, target_h, new_w)
            else:
                resized = bilinear_resize(char_crop, target_h, new_w)
            
            sq = np.zeros((28, 28), dtype=np.uint8)
            top = (28 - target_h) // 2
            left = (28 - new_w) // 2
            sq[top:top + target_h, left:left + new_w] = resized
            
            # Thêm nhiễu nhẹ
            if random.random() > 0.4:
                noise = np.random.normal(0, 10, (28, 28))
                sq = np.clip(sq.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                
            X_all.append(sq)
            y_all.append(cls_idx)
            
    # Bổ sung dữ liệu ký tự thật từ Roboflow nếu có
    if include_real_data:
        try:
            X_r, y_r = load_real_character_dataset()
            if len(X_r) > 0:
                print(f"-> Đã gộp thêm {len(X_r)} ký tự thực tế từ dataset Roboflow!")
                X_all.extend(list(X_r))
                y_all.extend(list(y_r))
        except Exception as e:
            print(f"Lưu ý: Không load được dữ liệu ký tự thật ({e}), dùng dữ liệu sinh.")
            
    X_all = np.array(X_all, dtype=np.uint8)
    y_all = np.array(y_all, dtype=np.int64)
    
    # Chia tập Train / Test = 80 / 20
    indices = np.random.permutation(len(X_all))
    split = int(0.8 * len(X_all))
    
    train_idx = indices[:split]
    test_idx = indices[split:]
    
    return X_all[train_idx], y_all[train_idx], X_all[test_idx], y_all[test_idx]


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
