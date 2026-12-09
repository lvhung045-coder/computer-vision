"""
Tiện ích đánh giá trên dataset Roboflow (định dạng YOLO):
  - Đọc tên lớp từ data.yaml (không cần PyYAML)
  - Ghép các box ký tự thành chuỗi biển số Ground Truth (hỗ trợ biển 1 dòng và 2 dòng)
  - Khoảng tin cậy Wilson 95% cho tỷ lệ
  - Nhận diện ảnh gốc của file Roboflow để phát hiện trùng giữa train và test
"""

import ast
import re
from typing import List, Optional, Tuple


def load_class_names(yaml_path: str) -> List[str]:
    text = open(yaml_path, encoding="utf-8").read()
    m = re.search(r"names:\s*(\[.*?\])", text, re.S)
    if not m:
        raise ValueError(f"Không tìm thấy 'names' trong {yaml_path}")
    return list(ast.literal_eval(m.group(1)))


def yolo_label_to_plate(
    label_path: str,
    names: List[str],
    img_w: int,
    img_h: int,
    two_line_ar: float = 2.5,
) -> Optional[str]:
    """
    Ghép các box ký tự trong file nhãn YOLO thành chuỗi biển số (viết liền, chữ hoa).

    Quy ước: lớp có tên dài hơn 1 ký tự ('license plates', ...) là khung biển số, không phải ký tự.
    Trả về None nếu không dùng được (không có ký tự, hoặc có nhiều hơn 1 biển trong ảnh).
    """
    chars: List[Tuple[float, float, float, str]] = []   # (x, y, h, ký tự)
    n_plate_boxes = 0
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:5])
            name = names[cls]
            if len(name) == 1:
                chars.append((x, y, h, name))
            else:
                n_plate_boxes += 1

    if not chars or n_plate_boxes > 1:
        return None

    xs = [c[0] for c in chars]
    ys = [c[1] for c in chars]
    mean_h = sum(c[2] for c in chars) / len(chars)
    extent_w = (max(xs) - min(xs)) * img_w
    extent_h = ((max(ys) - min(ys)) + mean_h) * img_h
    two_line = (extent_w / max(extent_h, 1e-6)) < two_line_ar

    if not two_line:
        return "".join(c[3] for c in sorted(chars, key=lambda c: c[0])).upper()

    # Biển 2 dòng: tách dòng tại khoảng trống lớn nhất theo trục y
    ys_sorted = sorted(ys)
    gaps = [ys_sorted[i + 1] - ys_sorted[i] for i in range(len(ys_sorted) - 1)]
    if not gaps:
        return "".join(c[3] for c in chars).upper()
    k = max(range(len(gaps)), key=gaps.__getitem__)
    split = (ys_sorted[k] + ys_sorted[k + 1]) / 2.0
    top = sorted((c for c in chars if c[1] <= split), key=lambda c: c[0])
    bottom = sorted((c for c in chars if c[1] > split), key=lambda c: c[0])
    return ("".join(c[3] for c in top) + "".join(c[3] for c in bottom)).upper()


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Khoảng tin cậy Wilson (mặc định 95%) cho tỷ lệ k/n. Trả về (thấp, cao) trong [0, 1]."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def source_id(filename: str) -> str:
    """'_GLK4813-copy_jpg.rf.8fc5...jpg' -> '_GLK4813-copy_jpg' (ảnh gốc trước khi Roboflow augment)."""
    return filename.split(".rf.")[0]
