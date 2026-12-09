"""
Phân biệt các ký tự dễ nhầm lẫn bằng đặc trưng tô-pô (Topology & Structural Geometry):
  - Bộ 6 / 8 / 9: SỐ LỖ và VỊ TRÍ LỖ (số 8: 2 lỗ; số 6: 1 lỗ ở dưới; số 9: 1 lỗ ở trên).
  - Bộ A / H: SỐ LỖ và ĐỘ SÂU RÃNH ĐỈNH (chữ A: 1 lỗ tam giác kín, đỉnh nhọn; chữ H: 0 lỗ, đỉnh mở 2 cột).

Tái sử dụng thuật toán Two-Pass Connected Component Labeling tự cài trong src/segmentation.py.
Chỉ can thiệp khi mạng CNN phân vân (confidence < conf_max) và kết luận hình học rõ ràng,
tuyệt đối không can thiệp khi mạng đã đoán chắc chắn.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.segmentation import connected_components_labeling

AMBIGUOUS_689 = {'6', '8', '9'}


def analyze_holes(char_img: np.ndarray, fg_thresh: int = 50, min_hole_area: int = 8) -> Optional[Dict]:
    """
    Đếm lỗ khép kín và vị trí tương đối theo chiều dọc (0 = mép trên, 1 = mép dưới).

    Args:
        char_img: ảnh ký tự 28x28 uint8, chữ sáng (255) trên nền tối (0).
    Returns:
        {'n_holes': int, 'rels': [float, ...]} hoặc None nếu ảnh rỗng.
    """
    fg = char_img > fg_thresh
    if int(fg.sum()) < 10:
        return None

    # Chỉ giữ thành phần liên thông lớn nhất của ký tự: loại chấm nhiễu / mảnh vụn
    fg_labels, fg_stats = connected_components_labeling(fg.astype(np.uint8), connectivity=8)
    if not fg_stats:
        return None
    main = max(fg_stats, key=lambda s: s['area'])
    fg = fg_labels == int(main['label'])
    if int(fg.sum()) < 10:
        return None

    ys, _ = np.where(fg)
    top, bottom = int(ys.min()), int(ys.max())
    height = max(bottom - top, 1)

    # Đệm 1 px nền để toàn bộ nền bên ngoài ký tự là MỘT thành phần liên thông
    bg = np.pad(~fg, 1, constant_values=True).astype(np.uint8)
    labels, stats = connected_components_labeling(bg, connectivity=4)
    outer = int(labels[0, 0])

    rels: List[float] = []
    for s in stats:
        if int(s['label']) == outer or s['area'] < min_hole_area:
            continue
        cy = s['centroid'][1] - 1          # bù 1 px đệm
        rels.append(float((cy - top) / height))
    return {'n_holes': len(rels), 'rels': rels}


def disambiguate_689(
    char_img: np.ndarray,
    top_k: List[Tuple[str, float]],
    conf: float,
    conf_max: float = 0.90,
    margin: float = 0.05,
) -> Optional[str]:
    """
    Trả về ký tự đã sửa ('6' / '8' / '9') hoặc None nếu không can thiệp.

    Điều kiện can thiệp:
      1. Mạng chưa chắc chắn (conf < conf_max).
      2. Top-2 của mạng đều thuộc {6, 8, 9}.
      3. Hình học cho kết luận rõ ràng và kết luận đó nằm trong top-2.
    """
    if conf >= conf_max or len(top_k) < 2:
        return None
    labels = [c for c, _ in top_k[:2]]
    if not set(labels) <= AMBIGUOUS_689:
        return None

    info = analyze_holes(char_img)
    if info is None:
        return None

    if info['n_holes'] >= 2:
        decision = '8'
    elif info['n_holes'] == 1:
        rel = info['rels'][0]
        if rel >= 0.5 + margin:
            decision = '6'
        elif rel <= 0.5 - margin:
            decision = '9'
        else:
            return None
    else:
        return None

    return decision if decision in labels else None


def disambiguate_ah(
    char_img: np.ndarray,
    top_k: List[Tuple[str, float]],
    conf: float,
    conf_max: float = 0.88,
) -> Optional[str]:
    """
    Phân biệt chữ 'A' vs 'H' bằng đặc trưng Tô-pô (Số lỗ khép kín) và độ sâu rãnh hở ở đỉnh.

    Quy tắc:
      - Chữ 'A': BẮT BUỘC có 1 lỗ khép kín (tam giác đỉnh), đỉnh hội tụ đóng kín trước hàng y=8.
      - Chữ 'H': HOÀN TOÀN KHÔNG CÓ LỖ KHÉP KÍN (n_holes == 0), đỉnh mở 2 cột tách rời (rãnh hở sâu >= 10px).

    Chỉ can thiệp khi:
      1. Mạng chưa chắc chắn (conf < conf_max).
      2. Top ứng viên có mặt 'A' hoặc 'H' (hoặc phân vân giữa A và chữ có nét đứng như H, N, 4).
      3. Kết luận tô-pô rõ ràng.
    """
    if conf >= conf_max or len(top_k) < 2:
        return None

    labels = [c for c, _ in top_k[:3]]
    has_a = 'A' in labels
    has_h = 'H' in labels

    # Chỉ xét khi top ứng viên có 'A' và 'H' (hoặc top-1 là 'A' nhưng conf < 0.60)
    if not (has_a and has_h):
        if top_k[0][0] == 'A' and conf < 0.60:
            pass
        elif top_k[0][0] == 'H' and conf < 0.60:
            pass
        else:
            return None

    info = analyze_holes(char_img)
    if info is None:
        return None

    # Đo độ sâu rãnh đỉnh ở cột trung tâm (x: 12..16)
    center_strip = char_img[:15, 12:16] > 50
    rows_with_fg = np.where(center_strip.any(axis=1))[0]
    top_depth = int(rows_with_fg[0]) if len(rows_with_fg) > 0 else 15

    # Trường hợp 1: Không có lỗ khép kín VÀ rãnh đỉnh mở sâu (>= 9px) -> Chắc chắn là chữ 'H'
    if info['n_holes'] == 0 and top_depth >= 9:
        return 'H'

    # Trường hợp 2: Có 1 lỗ khép kín ở nửa trên (rel < 0.70) -> Chắc chắn là chữ 'A'
    if info['n_holes'] == 1 and len(info['rels']) > 0 and info['rels'][0] < 0.70:
        return 'A'

    return None
