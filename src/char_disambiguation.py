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
    conf_max: float = 0.93,
    margin: float = 0.05,
) -> Optional[str]:
    """
    Trả về ký tự đã sửa ('6' / '8' / '9') hoặc None nếu không can thiệp.

    Điều kiện can thiệp:
      1. Mạng chưa chắc chắn (conf < conf_max).
      2. Nhãn dự đoán đứng đầu thuộc {6, 8, 9} và (top-2 đều thuộc {6, 8, 9}
         hoặc kết luận hình học rõ ràng có mặt trong top-3).
      3. Hình học cho kết luận rõ ràng và kết luận đó nằm trong danh sách ứng viên.
    """
    if conf >= conf_max or len(top_k) < 2:
        return None
    top2_labels = [c for c, _ in top_k[:2]]
    top3_labels = [c for c, _ in top_k[:3]]
    top2_all_ambig = set(top2_labels) <= AMBIGUOUS_689
    if not top2_all_ambig and top_k[0][0] not in AMBIGUOUS_689:
        return None

    info = analyze_holes(char_img)
    if info is None:
        return None

    if info['n_holes'] >= 2:
        decision = '8'
        return decision if (top2_all_ambig and decision in top2_labels) else None
    elif info['n_holes'] == 1:
        rel = info['rels'][0]
        # Kiểm tra độ hở hình học đối xứng giữa 6 / 8 / 9 để phân biệt:
        # - Số '6' thật: 1 lỗ nửa dưới VÀ khe mở rõ ở vùng trên-phải (y in [18%..48%], x >= 58%)
        # - Số '9' thật: 1 lỗ nửa trên VÀ khe mở rõ ở vùng dưới-trái (y in [52%..82%], x <= 42%)
        # - Số '8' bị đứt 1 pixel ở đỉnh/đáy: vẫn có cung khép dày ở cả hai vùng bên trên/dưới
        bin_ch = (char_img > 100).astype(np.uint8)
        fg_y, fg_x = np.nonzero(bin_ch)
        if len(fg_y) == 0:
            return None
        y0, y1 = int(fg_y.min()), int(fg_y.max()) + 1
        x0, x1 = int(fg_x.min()), int(fg_x.max()) + 1
        crop = bin_ch[y0:y1, x0:x1]
        ch_h, ch_w = crop.shape
        if ch_h < 8 or ch_w < 4:
            return None

        if rel >= 0.5 + margin:
            # Nếu CNN chọn '8', yêu cầu khe trên-phải thực sự hở trống (tránh sửa nhầm '8' đứt đỉnh nhỏ)
            if top_k[0][0] == '8':
                ur_y1, ur_y2 = int(0.18 * ch_h), max(int(0.18 * ch_h) + 1, int(0.46 * ch_h))
                ur_x1 = int(0.58 * ch_w)
                ur_fill = float(np.mean(crop[ur_y1:ur_y2, ur_x1:]))
                if ur_fill > 0.28:
                    return None
            decision = '6'
        elif rel <= 0.5 - margin:
            # Đối xứng: nếu CNN chọn '8', yêu cầu khe dưới-trái thực sự hở trống (tránh sửa nhầm '8' đứt đáy nhỏ)
            if top_k[0][0] == '8':
                ll_y1, ll_y2 = int(0.54 * ch_h), max(int(0.54 * ch_h) + 1, int(0.82 * ch_h))
                ll_x2 = max(1, int(0.42 * ch_w))
                ll_fill = float(np.mean(crop[ll_y1:ll_y2, :ll_x2]))
                if ll_fill > 0.28:
                    return None
            decision = '9'
        else:
            return None
        if top2_all_ambig and decision in top2_labels:
            return decision
        # Nếu lỗ nằm rất rõ ở nửa trên/dưới (rel >= 0.60 hoặc <= 0.40) và ứng viên có trong top-3
        if (rel >= 0.60 or rel <= 0.40) and decision in top3_labels:
            return decision
        return None
    else:
        return None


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

    # Kiểm tra khe hở đỉnh tổng quát (bền với chữ H nghiêng): trong 30% chiều cao trên cùng
    # có tồn tại hàng mà giữa điểm trái nhất và phải nhất có khoảng nền (2 cột đứng tách rời)
    fg = char_img > 50
    ys, xs = np.where(fg)
    top_open_rows = 0
    if len(ys) > 0:
        y_min, y_max = int(ys.min()), int(ys.max())
        h_char = max(y_max - y_min + 1, 1)
        for ry in range(y_min, min(y_min + max(3, int(0.30 * h_char)), 28)):
            row_xs = np.where(fg[ry])[0]
            if len(row_xs) >= 2:
                span = fg[ry, row_xs[0]:row_xs[-1] + 1]
                if np.sum(~span) >= 2:
                    top_open_rows += 1

    # Trường hợp 1: Không có lỗ khép kín VÀ đỉnh mở (rãnh trung tâm sâu >= 9px HOẶC >= 2 hàng đỉnh tách đôi) -> 'H'
    if info['n_holes'] == 0 and (top_depth >= 9 or (has_a and has_h and top_open_rows >= 2)):
        return 'H'

    # Trường hợp 2: Có 1 lỗ khép kín ở nửa trên (rel < 0.70) -> Chắc chắn là chữ 'A'
    if info['n_holes'] == 1 and len(info['rels']) > 0 and info['rels'][0] < 0.70:
        return 'A'

    return None


def disambiguate_17(
    char_img: np.ndarray,
    top_k: List[Tuple[str, float]],
    conf: float,
    conf_max: float = 0.93,
) -> Optional[str]:
    """
    Phân biệt số '1' vs '7' bằng cấu trúc thanh ngang đỉnh và góc trái trống:
      - Số '7': có thanh ngang ở đỉnh trải rộng gần hết bề ngang ký tự (topW >= 0.88),
        bề rộng tổng thể đủ lớn (w/h >= 0.45) và vùng giữa-trái hoàn toàn trống (midL <= 0.05).
      - Chỉ can thiệp khi mạng dự đoán '1' (conf < conf_max) và '7' nằm trong Top-3.
    """
    if conf >= conf_max or len(top_k) < 2:
        return None
    if top_k[0][0] != '1':
        return None
    top3_labels = [c for c, _ in top_k[:3]]
    if '7' not in top3_labels:
        return None

    fg = char_img > 50
    ys, xs = np.where(fg)
    if len(ys) < 10:
        return None

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    w_all = max(x1 - x0 + 1, 1)
    h_all = max(y1 - y0 + 1, 1)
    ar = w_all / float(h_all)

    top_band = fg[y0:y0 + max(3, int(0.22 * h_all)), x0:x1 + 1]
    top_cols = np.where(top_band.any(axis=0))[0]
    if len(top_cols) == 0:
        return None
    top_w_ratio = (int(top_cols.max()) - int(top_cols.min()) + 1) / float(w_all)

    mid_y1 = y0 + int(0.35 * h_all)
    mid_y2 = max(mid_y1 + 1, y0 + int(0.75 * h_all))
    mid_x2 = x0 + max(2, int(0.40 * w_all))
    mid_left_fill = float(fg[mid_y1:mid_y2, x0:mid_x2].mean())

    if ar >= 0.45 and top_w_ratio >= 0.88 and mid_left_fill <= 0.05:
        return '7'
    return None
