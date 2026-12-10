"""
Module phân đoạn ký tự (Character Segmentation) hoàn toàn tự cài đặt bằng NumPy/Python thuần.
Gồm:
  - Thuật toán gán nhãn thành phần liên thông (Connected Component Labeling - CCL) bằng Two-Pass Union-Find
  - Phân tích biểu đồ hình chiếu ngang (Horizontal Projection Profile) để phân loại biển 1 dòng vs 2 dòng
  - Bộ lọc ứng viên ký tự theo đặc trưng hình học (tỷ lệ w/h, chiều cao tương đối, diện tích)
  - Sắp xếp ký tự theo đúng thứ tự đọc chuẩn của biển số xe Việt Nam
  - Chuẩn hóa ký tự về kích thước chuẩn (28x28) căn giữa
"""

from typing import List, Tuple, Dict, Any, Optional
import numpy as np
from collections import deque
from src.preprocessing import rgb_to_gray, bilinear_resize, clahe
from src.binarization import otsu_threshold, adaptive_threshold


class DisjointSet:
    """Cấu trúc dữ liệu Disjoint Set (Union-Find) với Path Compression."""
    def __init__(self, size: int):
        self.parent = list(range(size))
        
    def find(self, i: int) -> int:
        path = []
        while self.parent[i] != i:
            path.append(i)
            i = self.parent[i]
        for node in path:
            self.parent[node] = i
        return i
        
    def union(self, i: int, j: int) -> int:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            if root_i < root_j:
                self.parent[root_j] = root_i
                return root_i
            else:
                self.parent[root_i] = root_j
                return root_j
        return root_i


def connected_components_labeling(bin_img: np.ndarray, connectivity: int = 8) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Thuật toán gán nhãn thành phần liên thông (Two-Pass Connected Component Labeling).
    Tự cài đặt bằng cấu trúc Union-Find, hỗ trợ liên thông 4 hoặc 8 hướng.
    Không dùng cv2.connectedComponentsWithStats.
    
    Args:
        bin_img: Ảnh nhị phân uint8 (foreground là > 0, background là 0).
        connectivity: 4 hoặc 8 (mặc định 8 liên thông).
    Returns:
        (labels_matrix, stats_list)
        stats_list chứa danh sách dict các thành phần:
          { 'label': int, 'bbox': (x, y, w, h), 'area': int, 'centroid': (cx, cy) }
    """
    h, w = bin_img.shape
    labeled = np.zeros((h, w), dtype=np.int32)
    
    uf = DisjointSet(h * w + 2)
    next_label = 1
    
    # PASS 1: Gán nhãn tạm thời và ghi nhận tương đương
    for y in range(h):
        for x in range(w):
            if bin_img[y, x] == 0:
                continue
                
            neighbors = []
            if connectivity == 8:
                # 4 lân cận đã duyệt trước đó: Tây-Bắc, Bắc, Đông-Bắc, Tây
                if y > 0 and x > 0 and labeled[y - 1, x - 1] > 0:
                    neighbors.append(labeled[y - 1, x - 1])
                if y > 0 and labeled[y - 1, x] > 0:
                    neighbors.append(labeled[y - 1, x])
                if y > 0 and x < w - 1 and labeled[y - 1, x + 1] > 0:
                    neighbors.append(labeled[y - 1, x + 1])
                if x > 0 and labeled[y, x - 1] > 0:
                    neighbors.append(labeled[y, x - 1])
            else:
                # 4-connectivity: Bắc, Tây
                if y > 0 and labeled[y - 1, x] > 0:
                    neighbors.append(labeled[y - 1, x])
                if x > 0 and labeled[y, x - 1] > 0:
                    neighbors.append(labeled[y, x - 1])
                    
            if len(neighbors) == 0:
                labeled[y, x] = next_label
                next_label += 1
            else:
                min_neighbor = min(neighbors)
                labeled[y, x] = min_neighbor
                for nb in neighbors:
                    uf.union(min_neighbor, nb)
                    
    # PASS 2: Giải quyết các nhãn tương đương
    final_labels_map = {}
    canonical_id = 1
    
    for y in range(h):
        for x in range(w):
            if labeled[y, x] > 0:
                root = uf.find(labeled[y, x])
                if root not in final_labels_map:
                    final_labels_map[root] = canonical_id
                    canonical_id += 1
                labeled[y, x] = final_labels_map[root]
                
    # Thu thập thống kê bounding box và diện tích
    num_components = canonical_id - 1
    if num_components == 0:
        return labeled, []
        
    comp_min_x = np.full(num_components + 1, w, dtype=np.int32)
    comp_max_x = np.full(num_components + 1, -1, dtype=np.int32)
    comp_min_y = np.full(num_components + 1, h, dtype=np.int32)
    comp_max_y = np.full(num_components + 1, -1, dtype=np.int32)
    comp_area = np.zeros(num_components + 1, dtype=np.int32)
    comp_sum_x = np.zeros(num_components + 1, dtype=np.float64)
    comp_sum_y = np.zeros(num_components + 1, dtype=np.float64)
    
    y_idx, x_idx = np.where(labeled > 0)
    lbls = labeled[y_idx, x_idx]
    
    for y, x, lbl in zip(y_idx, x_idx, lbls):
        if x < comp_min_x[lbl]: comp_min_x[lbl] = x
        if x > comp_max_x[lbl]: comp_max_x[lbl] = x
        if y < comp_min_y[lbl]: comp_min_y[lbl] = y
        if y > comp_max_y[lbl]: comp_max_y[lbl] = y
        comp_area[lbl] += 1
        comp_sum_x[lbl] += x
        comp_sum_y[lbl] += y
        
    stats = []
    for lbl in range(1, num_components + 1):
        x = int(comp_min_x[lbl])
        y = int(comp_min_y[lbl])
        bw = int(comp_max_x[lbl] - x + 1)
        bh = int(comp_max_y[lbl] - y + 1)
        area = int(comp_area[lbl])
        cx = float(comp_sum_x[lbl] / max(area, 1))
        cy = float(comp_sum_y[lbl] / max(area, 1))
        
        stats.append({
            'label': lbl,
            'bbox': (x, y, bw, bh),
            'area': area,
            'centroid': (cx, cy)
        })
        
    return labeled, stats


def detect_plate_layout(plate_shape: Tuple[int, int], bin_img: np.ndarray, hint: Optional[str] = None) -> str:
    """
    Xác định loại biển số là 1 dòng (ô tô dài) hay 2 dòng (xe máy / ô tô vuông).
    Dựa trên:
      1. Gợi ý từ tầng phát hiện (YOLO cls 20 vs 21) nếu có
      2. Tỷ lệ khung hình (Aspect Ratio = Width / Height)
      3. Biểu đồ hình chiếu ngang (Horizontal Projection Profile)
    """
    # Tỷ lệ khung hình thực tế
    h, w = plate_shape[:2]
    aspect_ratio = w / float(max(h, 1))
    
    # Biển 1 dòng chuẩn VN (520x110 mm) có AR ~ 4.7
    if aspect_ratio >= 3.2:
        return '1_line'
    # Biển 2 dòng chuẩn VN (190x140 mm) có AR ~ 1.35
    elif aspect_ratio <= 1.6:
        return '2_line'
        
    if hint in ['1_line', '2_line']:
        return hint
        
    # Phân tích biểu đồ chiếu ngang (Horizontal Projection Profile)
    # Cắt mép viền trên/dưới trước khi chiếu
    my = max(2, int(h * 0.10))
    proj = np.sum(bin_img[my:h - my, :] > 0, axis=1).astype(np.float32)
    
    proj_h = proj.shape[0]
    mid_start = int(proj_h * 0.35)
    mid_end = int(proj_h * 0.65)
    if mid_end > mid_start:
        mid_min = np.min(proj[mid_start:mid_end])
        max_top = np.max(proj[:mid_start]) if mid_start > 0 else 1
        max_bot = np.max(proj[mid_end:]) if mid_end < proj_h else 1
        peak_avg = (max_top + max_bot) / 2.0
        if peak_avg > 0 and mid_min < 0.40 * peak_avg:
            return '2_line'
            
    return '1_line' if aspect_ratio >= 1.85 else '2_line'


def clear_border_artifacts(bin_img: np.ndarray, labeled: Optional[np.ndarray] = None, stats: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
    """
    Tự động tách và loại bỏ viền khung nẹp biển inox bao quanh (Automatic Border Clearance).
    Bảo vệ tuyệt đối các ký tự ở sát mép biển số (như số 1, 4, 7) bằng cơ chế:
      - Nếu thành phần viền ăn sâu vào vùng trong của biển (dấu hiệu có ký tự chạm vào viền),
        chỉ bóc lớp viền mỏng sát mép ảnh rồi chạy lại CCL để giải cứu ký tự bên trong
        thay vì xóa trắng cả cụm.
    """
    h, w = bin_img.shape
    if labeled is None or stats is None:
        labeled, stats = connected_components_labeling(bin_img, connectivity=8)
    out = bin_img.copy()
    rim_y = max(2, int(round(0.08 * h)))
    rim_x = max(2, int(round(0.05 * w)))

    for comp in stats:
        x, y, bw, bh = comp['bbox']
        fill = comp['area'] / float(max(bw * bh, 1))
        touches_top = (y <= 1)
        touches_bot = (y + bh >= h - 1)
        touches_left = (x <= 1)
        touches_right = (x + bw >= w - 1)
        
        spans_v = touches_top and touches_bot   # Khung nẹp dọc bắc từ trên xuống dưới
        spans_h = touches_left and touches_right # Khung nẹp ngang bắc từ trái sang phải
        long_h = (bw >= 0.55 * w) and (bh <= 0.30 * h) and (touches_top or touches_bot)
        long_v = (bh >= 0.80 * h) and (bw <= 0.25 * w) and (touches_left or touches_right)
        corner = (touches_top or touches_bot) and (touches_left or touches_right) and (fill < 0.22) and (bw >= 0.40 * w or bh >= 0.40 * h)
        flat_top_bot = (y <= 4 or y + bh >= h - 4) and (bh <= max(3, int(0.08 * h))) and (bw > bh)
        slanted_frame_bar = (bw >= 2.0 * bh) and (bw >= 0.38 * w) and (bh <= 0.28 * h)
        
        if spans_v or spans_h or long_h or long_v or corner or flat_top_bot or slanted_frame_bar:
            comp_mask = (labeled == comp['label'])
            out[comp_mask] = 0

            # Giải cứu ký tự vô tình chạm dính vào khung viền biển (vd: số 1, số 4 chạm mép trên/dưới)
            if (spans_h or spans_v or corner) and (bh > 0.32 * h and bw > 0.25 * w):
                interior = comp_mask.copy()
                # 1. Tìm và cắt các dải viền ngang bám sát mép trên/dưới (tối đa 16% chiều cao)
                # Quét từ mép ngoài vào trong và DỪNG ngay khi đã đi qua thanh viền sang khe hở nền trắng
                # (tránh nhảy qua khe hở cắt cụt nét ngang đỉnh của chữ 7, 5, T, F)
                top_scan = min(max(rim_y + 2, int(round(0.16 * h))), h)
                bot_scan = max(0, h - max(rim_y + 2, int(round(0.16 * h))))
                last_top_bar = -1
                seen_top_bar = False
                top_gap = 0
                for ry in range(top_scan):
                    if np.mean(interior[ry, :]) >= 0.35:
                        interior[ry, :] = False
                        last_top_bar = ry
                        seen_top_bar = True
                        top_gap = 0
                    elif seen_top_bar:
                        top_gap += 1
                        if top_gap >= 2:
                            break
                if last_top_bar >= 0:
                    interior[:last_top_bar + 1, :] = False
                else:
                    interior[:min(2, rim_y), :] = False

                first_bot_bar = h - rim_y
                for ry in range(bot_scan, h):
                    if np.mean(interior[ry, :]) >= 0.35:
                        interior[ry, :] = False
                        if ry < first_bot_bar:
                            first_bot_bar = ry
                interior[first_bot_bar:, :] = False

                for rx in range(min(rim_x + 2, w)):
                    if np.mean(interior[:, rx]) >= 0.38:
                        interior[:, rx] = False
                for rx in range(max(0, w - rim_x - 2), w):
                    if np.mean(interior[:, rx]) >= 0.38:
                        interior[:, rx] = False
                interior[:, :rim_x] = False
                interior[:, max(0, w - rim_x):] = False

                if np.any(interior):
                    sub_lbl, sub_stats = connected_components_labeling(interior.astype(np.uint8) * 255, connectivity=8)
                    for sc in sub_stats:
                        sx, sy, sbw, sbh = sc['bbox']
                        s_fill = sc['area'] / float(max(sbw * sbh, 1))
                        s_ar = sbw / float(max(sbh, 1))
                        # Không giải cứu thanh nẹp khung nằm sát 2 mép trái/phải của biển (chỉ giải cứu vùng lõi giữa)
                        near_side_edge = (sx < int(0.14 * w)) or (sx + sbw > int(0.86 * w))
                        if near_side_edge:
                            continue
                        # Chỉ giữ lại các khối có hình dáng ký tự thật (không phải mảnh viền ngang/dọc)
                        if (0.18 * h <= sbh <= 0.75 * h) and (sbw <= 0.35 * w) and (0.06 <= s_ar <= 1.35) and (s_fill >= 0.22):
                            out[sub_lbl == sc['label']] = 255

    # Cơ chế bảo vệ an toàn: nếu tách viền vô tình xóa sạch chữ (còn < 4% tiền cảnh trong khi đầu vào >= 12%),
    # chỉ bóc lớp viền mỏng 3% quanh 4 mép thay vì trả về ảnh đen trống!
    if float(np.mean(bin_img > 0)) >= 0.12 and float(np.mean(out > 0)) < 0.04:
        safe = bin_img.copy()
        py = max(1, int(round(0.03 * h)))
        px = max(1, int(round(0.03 * w)))
        safe[:py, :] = 0
        safe[h - py:, :] = 0
        safe[:, :px] = 0
        safe[:, w - px:] = 0
        return safe
    return out


def prepare_binary_plate(plate_img: np.ndarray, hint_layout: Optional[str] = None) -> np.ndarray:
    """
    Chuẩn hóa ảnh biển số về ảnh nhị phân với chữ là màu trắng (255) và nền là màu đen (0).
    Kết hợp đa chiến lược nhị phân thích nghi (Adaptive Preprocessing & Multi-Threshold Fusion):
      1. Otsu trên ảnh CLAHE cục bộ
      2. Sauvola thresholding thích nghi độ tương phản cục bộ
      3. Adaptive Gaussian thresholding
      4. Otsu trực tiếp trên ảnh mức xám gốc
    Sau đó áp dụng Tách viền khung tự động (Border Clearance) và chấm điểm số lượng ký tự hợp lệ
    để chọn ra ảnh nhị phân chất lượng cao nhất phục vụ tách ký tự.
    """
    from src.binarization import sauvola_threshold
    from src.morphology import erosion
    
    # Khử dải cờ đỏ "VIE" dán trang trí ở mép trái biển số (chỉ khi dải đỏ tập trung ở 25% mép trái,
    # KHÔNG ảnh hưởng biển quân sự nền đỏ toàn biển vì biển đỏ có mật độ đỏ > 5% ở phần bên phải)
    work_img = plate_img
    if plate_img.ndim == 3 and plate_img.shape[2] >= 3:
        r_ch = plate_img[:, :, 0].astype(np.int16)
        g_ch = plate_img[:, :, 1].astype(np.int16)
        b_ch = plate_img[:, :, 2].astype(np.int16)
        red_mask = (r_ch > 130) & ((r_ch - g_ch) > 55) & ((r_ch - b_ch) > 55)
        w_p = plate_img.shape[1]
        left_lim = max(1, int(0.25 * w_p))
        red_left_ratio = float(np.mean(red_mask[:, :left_lim]))
        red_right_ratio = float(np.mean(red_mask[:, left_lim:]))
        if red_left_ratio >= 0.12 and red_right_ratio < 0.05:
            work_img = plate_img.copy()
            # Xóa toàn bộ dải cờ đỏ + ngôi sao vàng/chữ VIE bên trong dải đỏ phía trái thành nền sáng
            red_cols = np.where(np.mean(red_mask[:, :left_lim], axis=0) >= 0.25)[0]
            if len(red_cols) > 0:
                cut_col = min(w_p - 1, int(red_cols[-1]) + 2)
                work_img[:, :cut_col] = 255
    
    gray = rgb_to_gray(work_img) if work_img.ndim == 3 else work_img.copy()
    ph, pw = gray.shape[:2]
    
    # Hàm đảm bảo chữ trắng nền đen
    def _ensure_text_white(b: np.ndarray) -> np.ndarray:
        if np.mean(b > 0) > 0.55:
            return (255 - b).astype(np.uint8)
        return b
    
    # 1. Otsu trên ảnh CLAHE cục bộ
    gray_cl = clahe(gray, clip_limit=2.0)
    _, b_clahe_raw = otsu_threshold(gray_cl, invert=True)
    b_clahe_raw = _ensure_text_white(b_clahe_raw)
    b_clahe = clear_border_artifacts(b_clahe_raw)
    
    # 2. Phân ngưỡng Sauvola
    b_sauvola = sauvola_threshold(gray, win=17, k=0.15, invert=True)
    b_sauvola = _ensure_text_white(b_sauvola)
    b_sauvola = clear_border_artifacts(b_sauvola)
    
    # 3. Phân ngưỡng thích nghi cục bộ (Adaptive Gaussian chuẩn c=10)
    b_adapt = adaptive_threshold(gray, block_size=15, c=10.0, method='gaussian', invert=True)
    b_adapt = _ensure_text_white(b_adapt)
    b_adapt = clear_border_artifacts(b_adapt)
    
    # 4. Otsu trên ảnh xám gốc
    _, b_raw = otsu_threshold(gray, invert=True)
    b_raw = _ensure_text_white(b_raw)
    b_raw = clear_border_artifacts(b_raw)

    def _score_binary_option(b_opt: np.ndarray) -> Tuple[float, int]:
        lay = detect_plate_layout((ph, pw), b_opt, hint=hint_layout)
        _, stats = connected_components_labeling(b_opt, connectivity=8)
        cands = filter_character_candidates(stats, ph, pw, lay, bin_img=b_opt)
        nc = len(cands)
        fg_ratio = float(np.mean(b_opt > 0))
        if nc in [8, 9]:
            base_score = 100.0
        elif nc == 7:
            base_score = 85.0
        elif nc == 10:
            base_score = 70.0
        elif 4 <= nc <= 6:
            base_score = nc * 12.0
        else:
            base_score = max(0.0, 30.0 - abs(nc - 8) * 8.0)
        penalty = abs(fg_ratio - 0.20) * 30.0
        if len(cands) >= 4:
            heights = [c['bbox'][3] for c in cands]
            cv_h = float(np.std(heights)) / (float(np.mean(heights)) + 1e-5)
            penalty += cv_h * 20.0
        return base_score - penalty, nc

    # Tầng 1 (Nhanh & Chuẩn): 4 chiến lược chính
    stage1_options = [('clahe', b_clahe), ('sauvola', b_sauvola), ('adapt', b_adapt), ('raw', b_raw)]
    best_bin = b_clahe
    best_score = -1e9
    best_nc = 0
    for _, b_opt in stage1_options:
        sc, nc = _score_binary_option(b_opt)
        if sc > best_score:
            best_score = sc
            best_bin = b_opt
            best_nc = nc

    # Tầng 2 (Giải cứu có điều kiện — CHỈ chạy khi Tầng 1 tách thiếu < 7 ký tự do dính chữ hoặc tương phản thấp):
    # Không chạy trên ảnh rõ nét để vừa giữ tốc độ cao vừa không sinh ký tự nhiễu thừa!
    if best_nc < 7:
        b_adapt_low = adaptive_threshold(gray, block_size=15, c=5.0, method='gaussian', invert=True)
        b_adapt_low = _ensure_text_white(b_adapt_low)
        b_adapt_low = clear_border_artifacts(b_adapt_low)

        b_erode = erosion(b_clahe_raw)
        b_erode = clear_border_artifacts(b_erode)

        for b_opt in (b_adapt_low, b_erode):
            sc, nc = _score_binary_option(b_opt)
            if sc > best_score:
                best_score = sc
                best_bin = b_opt
                best_nc = nc

    return best_bin


def filter_character_candidates(
    stats: List[Dict[str, Any]],
    plate_h: int,
    plate_w: int,
    layout: str,
    bin_img: Optional[np.ndarray] = None
) -> List[Dict[str, Any]]:
    """
    Lọc các vùng liên thông để chọn ra đúng các ký tự, loại bỏ:
      - Ốc vít và chấm phân cách nhỏ
      - Viền biển số ngoài mép
      - Vệt ố bẩn hoặc bóng xe
    
    Dựa trên các đặc trưng hình học chuẩn:
      - Chiều cao tương đối: h_char / H_plate
      - Tỷ lệ khung hình ký tự: w_char / h_char (thường từ 0.15 đến 0.85, số 1 rất hẹp ~0.15)
      - Vị trí: không dính sát hoàn toàn mép biên ngoài của biển
    """
    candidates = []
    
    if layout == '1_line':
        min_h_ratio = 0.15   # nới rộng (cũ: 0.18) cho ảnh thực tế nhỏ
        max_h_ratio = 0.95
        max_w_ratio = 0.40   # nới rộng (cũ: 0.35) cho số 0/O rộng
    else:
        min_h_ratio = 0.12   # nới rộng (cũ: 0.18) cho ảnh biển xe máy nhỏ
        max_h_ratio = 0.70   # nới rộng (cũ: 0.65)
        max_w_ratio = 0.55   # nới rộng (cũ: 0.45)
        
    # Ngưỡng diện tích thích nghi — quan trọng cho ảnh crop nhỏ từ xa (số 1, 7 nét mảnh chỉ ~8-16px)
    min_area = max(7 if plate_h <= 35 else 10, int(0.0005 * plate_h * plate_w))
    max_area = int(0.14 * plate_h * plate_w)
    
    # 1. Bỏ trước các vết nẹp viền mỏng chạm sát biên hoặc mảng phản quang lùn ở mép ngoài
    min_border_w = max(1, int(0.012 * plate_w))
    valid_stats = []
    for comp in stats:
        x, y, w, h = comp['bbox']
        # Bỏ nét rác siêu mỏng chạm mép
        if w <= min_border_w and (x <= min_border_w or x + w >= plate_w - min_border_w):
            continue
        # Bỏ mảng phản quang viền nẹp chạm mép ngoài mà chiều cao quá thấp (< 22% chiều cao biển)
        touches_edge = (x <= 1) or (x + w >= plate_w - 1) or (y <= 1) or (y + h >= plate_h - 1)
        if touches_edge and h < 0.22 * plate_h:
            continue
        # Bỏ vệt viền/nẹp/ốc chạm sát mép trái hoặc phải có mật độ lấp đầy thấp (fill factor < 0.25)
        # HOẶC là thanh viền dọc cực mảnh (w/h < 0.16 và w <= 5% chiều rộng biển) dính sát mép trái/phải
        fill = comp['area'] / float(max(w * h, 1))
        touches_side = (x <= 1 or x + w >= plate_w - 1)
        if touches_side and fill < 0.25:
            continue
        if touches_side and (w / float(max(h, 1)) < 0.16) and (w <= max(4, int(0.05 * plate_w))):
            continue
        c_dict = dict(comp)
        c_dict['labels'] = [comp['label']]
        valid_stats.append(c_dict)
        
    # 2. Hợp nhất các nét ký tự bị đứt rời theo trục dọc (chỉ trong nội bộ 1 dòng, không gộp xuyên dòng!)
    merged_stats = []
    skip_indices = set()
    for i in range(len(valid_stats)):
        if i in skip_indices:
            continue
        c1 = valid_stats[i]
        x1, y1, w1, h1 = c1['bbox']
        cur_comp = dict(c1)
        for j in range(i + 1, len(valid_stats)):
            if j in skip_indices:
                continue
            c2 = valid_stats[j]
            x2, y2, w2, h2 = c2['bbox']
            # Kiểm tra độ chồng lấp ngang (x overlap)
            x_ol = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            min_w = min(w1, w2)
            if min_w > 0 and x_ol >= 0.40 * min_w:
                y_top = min(y1, y2)
                y_bot = max(y1 + h1, y2 + h2)
                comb_h = y_bot - y_top
                comb_x = min(x1, x2)
                comb_w = max(x1 + w1, x2 + w2) - comb_x
                # Giới hạn chiều cao sau khi gộp: biển 2 dòng mỗi ký tự chỉ cao tối đa 38% plate_h!
                max_allowed_h = 0.85 * plate_h if layout == '1_line' else 0.38 * plate_h
                # Khe hở đứt nét chỉ là 1-3px, không được phép gộp khoảng cách lớn giữa 2 dòng
                max_v_gap = max(2, int(0.05 * plate_h))
                is_vert_close = (abs(y2 - (y1 + h1)) <= max_v_gap or abs(y1 - (y2 + h2)) <= max_v_gap or (y2 <= y1 + h1 and y1 <= y2 + h2))
                # Cho phép gộp nét ngang mảnh (h >= 2, vd: thanh ngang của số 7 trên ảnh nhỏ) với thân dọc
                is_valid_pair = (h1 >= 2 and h2 >= 2) and (comb_w <= 1.25 * comb_h) and (comb_w <= 0.25 * plate_w)
                if is_valid_pair and comb_h <= max_allowed_h and is_vert_close:
                    cur_comp['bbox'] = (comb_x, y_top, comb_w, comb_h)
                    cur_comp['area'] = c1['area'] + c2['area']
                    cur_comp['centroid'] = (comb_x + comb_w / 2.0, y_top + comb_h / 2.0)
                    cur_comp['labels'] = cur_comp['labels'] + c2.get('labels', [c2['label']])
                    skip_indices.add(j)
                    break
            else:
                # Cho phép gộp mẩu thanh ngang trên bên trái bị đứt 1px của số '7' với thân dọc mảnh kế bên
                # Điều kiện chặt: 1 mảnh là mẩu đỉnh nhỏ (h <= 0.25*H), mảnh kia là thân dọc mảnh (w/h < 0.32),
                # cùng mép trên (|y1 - y2| <= 1) và cách ngang tối đa 1px.
                pair = None
                if (h1 <= 0.25 * plate_h and h2 >= 0.30 * plate_h and (w2 / float(max(h2, 1))) < 0.32):
                    cap, stem = (x1, y1, w1, h1), (x2, y2, w2, h2)
                    pair = (cap, stem)
                elif (h2 <= 0.25 * plate_h and h1 >= 0.30 * plate_h and (w1 / float(max(h1, 1))) < 0.32):
                    cap, stem = (x2, y2, w2, h2), (x1, y1, w1, h1)
                    pair = (cap, stem)
                if pair is not None:
                    (cx, cy, cw, ch), (sx, sy, sw, sh) = pair
                    h_gap = sx - (cx + cw)
                    if 0 <= h_gap <= 1 and abs(cy - sy) <= 1 and cw <= max(4, int(0.08 * plate_w)):
                        comb_x = min(x1, x2)
                        comb_y = min(y1, y2)
                        comb_w = max(x1 + w1, x2 + w2) - comb_x
                        comb_h = max(y1 + h1, y2 + h2) - comb_y
                        if comb_w <= 0.85 * comb_h:
                            cur_comp['bbox'] = (comb_x, comb_y, comb_w, comb_h)
                            cur_comp['area'] = c1['area'] + c2['area']
                            cur_comp['centroid'] = (comb_x + comb_w / 2.0, comb_y + comb_h / 2.0)
                            cur_comp['labels'] = cur_comp['labels'] + c2.get('labels', [c2['label']])
                            skip_indices.add(j)
                            break
        merged_stats.append(cur_comp)

    for comp in merged_stats:
        x, y, w, h = comp['bbox']
        area = comp['area']
        
        # Bỏ artifact vệt nẹp biên hoặc nét rác mỏng ở mép
        if w <= min_border_w and (x <= min_border_w or x + w >= plate_w - min_border_w):
            continue
        
        # Bỏ viền mép ngoài hoặc các đường bao lớn
        if w > max_w_ratio * plate_w:
            continue
        if h > max_h_ratio * plate_h:
            continue
            
        # Bỏ góc khung viền biển số dính sát mép ngoài (chỉ khi diện tích quá lớn)
        if (x <= 0 or x + w >= plate_w) and (y <= 0 or y + h >= plate_h) and (w >= 0.35 * plate_w or h >= 0.40 * plate_h):
            continue
        if y == 0 and h > 0.40 * plate_h and (x + w >= plate_w - 1) and w > 0.30 * plate_w:
            continue
            
        h_ratio = h / float(plate_h)
        w_h_ratio = w / float(max(h, 1))
        
        # Tiêu chí chiều cao
        if not (min_h_ratio <= h_ratio <= max_h_ratio):
            continue
            
        # Tiêu chí tỷ lệ rộng / cao (chữ số và chữ cái tiếng Việt, nới cho số 1 nét mảnh)
        tall_enough = (h >= 0.28 * plate_h)
        min_ratio = 0.035 if tall_enough else 0.06
        if not (min_ratio <= w_h_ratio <= 1.5):
            continue
            
        # Tiêu chí diện tích
        if not (min_area <= area <= max_area):
            continue

        # Loại bỏ khối đặc hình vuông/tròn (đinh ốc, đinh tán chống trộm, vết bùn đặc):
        # Mọi ký tự rộng (w/h >= 0.42) đều có khoảng trống bên trong nên mật độ lấp đầy < 0.78;
        # chỉ nét dọc mảnh ('1'/'I' với w/h < 0.35) mới có thể đặc >= 0.78.
        fill_c = area / float(max(w * h, 1))
        if w_h_ratio >= 0.42 and fill_c >= 0.78:
            continue
            
        candidates.append(comp)

    # Loại bỏ nhiễu hạt quá nhỏ hoặc dấu gạch ngang/ốc vít quá lùn so với kích thước trung vị của các ký tự thật
    if len(candidates) >= 6:
        med_area = float(np.median([c['area'] for c in candidates]))
        med_h = float(np.median([c['bbox'][3] for c in candidates]))
        candidates = [
            c for c in candidates
            if (c['area'] >= 0.22 * med_area or c['bbox'][3] >= 0.35 * plate_h)
            and c['bbox'][3] >= 0.55 * med_h
        ]
        
    # Tự động tách các ký tự bị dính liền do độ phân giải thấp (Vertical Projection Valley Splitting)
    # CHỈ kích hoạt khi tổng số ứng viên đang bị thiếu (< 8 ký tự) VÀ có khối rộng gần gấp 2–3 lần trung vị:
    if 2 <= len(candidates) < 8:
        widths = [c['bbox'][2] for c in candidates]
        med_w = float(np.median(widths))
        if med_w >= max(6.0, 0.04 * plate_w):
            split_candidates = []
            for c in candidates:
                bx, by, bw, bh = c['bbox']
                ar_char = bw / float(max(bh, 1))
                # Xác định số mảnh cần tách (2 ký tự dính hoặc 3 ký tự dính)
                n_parts = 1
                if bw >= 2.75 * med_w and ar_char >= 1.25 and len(candidates) <= 6:
                    n_parts = 3
                elif bw >= 1.85 * med_w and ar_char >= 0.80:
                    n_parts = 2

                if n_parts > 1:
                    # Tìm điểm thung lũng chiếu dọc (cột ít nét trắng nhất) quanh vị trí chia tự nhiên
                    cuts = [0]
                    if bin_img is not None:
                        roi = (bin_img[by:by + bh, bx:bx + bw] > 0).astype(np.int32)
                        col_proj = np.sum(roi, axis=0)
                    else:
                        col_proj = None
                    for k in range(1, n_parts):
                        center = int(round(k * bw / float(n_parts)))
                        win = max(2, int(round(0.18 * bw)))
                        lo = max(cuts[-1] + 2, center - win)
                        hi = min(bw - 2, center + win)
                        if col_proj is not None and lo < hi:
                            best_x = lo + int(np.argmin(col_proj[lo:hi + 1]))
                        else:
                            best_x = center
                        cuts.append(best_x)
                    cuts.append(bw)

                    for idx_p in range(n_parts):
                        px1, px2 = cuts[idx_p], cuts[idx_p + 1]
                        pw_p = max(1, px2 - px1)
                        split_candidates.append({
                            'label': c['label'],
                            'bbox': (bx + px1, by, pw_p, bh),
                            'area': max(1, int(round(c['area'] * (pw_p / float(max(bw, 1)))))),
                            'centroid': (bx + px1 + pw_p / 2.0, by + bh / 2.0)
                        })
                else:
                    split_candidates.append(c)
            candidates = split_candidates
            
    return candidates


def sort_characters(
    candidates: List[Dict[str, Any]],
    plate_h: int,
    layout: str,
    plate_w: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Sắp xếp các ký tự theo đúng thứ tự đọc tự nhiên của biển số Việt Nam:
      - Biển 1 dòng: Từ trái sang phải theo tọa độ x.
      - Biển 2 dòng:
          + Phân tách Dòng 1 và Dòng 2 dựa trên khe hở dọc lớn nhất giữa các tâm ký tự
          + Sắp xếp từng dòng từ trái sang phải theo x
          + Nối Line 1 + Line 2.
    """
    if layout == '1_line':
        sorted_cands = sorted(candidates, key=lambda c: c['bbox'][0])
        # Lọc bỏ artifact mép trái nếu có >= 9 ký tự mà ký tự đầu tiên bị lùn bất thường do nẹp viền
        if len(sorted_cands) >= 9:
            c0 = sorted_cands[0]
            rest = sorted_cands[1:]
            med_h_rest = float(np.median([c['bbox'][3] for c in rest]))
            max_left = max(4, int(0.035 * plate_w)) if plate_w is not None else 10
            if c0['bbox'][3] < 0.82 * med_h_rest and c0['bbox'][0] <= max_left:
                sorted_cands = rest
        for c in sorted_cands:
            c['line'] = 1
        return sorted_cands
        
    # Biển 2 dòng
    cy_list = [c['centroid'][1] for c in candidates]
    if len(cy_list) == 0:
        return candidates
        
    # Kiểm tra an toàn: Nếu độ lệch tâm y giữa các ký tự quá nhỏ (< 0.22 * H),
    # chứng tỏ toàn bộ ký tự nằm chung một hàng ngang -> Sắp xếp 1 dòng theo x!
    if (max(cy_list) - min(cy_list)) < 0.22 * plate_h:
        return sorted(candidates, key=lambda c: c['bbox'][0])
        
    # Tìm khe hở theo chiều dọc lớn nhất giữa 2 dòng ký tự
    sorted_by_y = sorted(candidates, key=lambda c: c['centroid'][1])
    best_gap = -1.0
    split_y = plate_h / 2.0
    for i in range(len(sorted_by_y) - 1):
        y_curr = sorted_by_y[i]['centroid'][1]
        y_next = sorted_by_y[i + 1]['centroid'][1]
        mid = (y_curr + y_next) / 2.0
        gap = y_next - y_curr
        if 0.20 * plate_h <= mid <= 0.80 * plate_h and gap > best_gap:
            best_gap = gap
            split_y = mid
            
    line1 = [c for c in candidates if c['centroid'][1] < split_y]
    line2 = [c for c in candidates if c['centroid'][1] >= split_y]
    
    # Sắp xếp từng dòng từ trái sang phải
    line1_sorted = sorted(line1, key=lambda c: c['bbox'][0])
    line2_sorted = sorted(line2, key=lambda c: c['bbox'][0])
    
    # Lọc bỏ artifact chạm mép ở từng dòng nếu số ký tự thừa (chuẩn dòng 1 tối đa 4 ký tự; dòng 2 tối đa 5 số)
    if len(line1_sorted) > 4 and plate_w is not None:
        c0 = line1_sorted[0]
        med_a1 = float(np.median([c['area'] for c in line1_sorted[1:]]))
        if c0['bbox'][0] <= max(4, int(0.04 * plate_w)) and c0['area'] < 0.45 * med_a1:
            line1_sorted = line1_sorted[1:]
            
    if len(line2_sorted) > 5 and plate_w is not None:
        c0 = line2_sorted[0]
        med_a2 = float(np.median([c['area'] for c in line2_sorted[1:]]))
        if c0['bbox'][0] <= max(4, int(0.04 * plate_w)) and c0['area'] < 0.45 * med_a2:
            line2_sorted = line2_sorted[1:]
        elif len(line2_sorted) > 5:
            cend = line2_sorted[-1]
            med_a2 = float(np.median([c['area'] for c in line2_sorted[:-1]]))
            if (cend['bbox'][0] + cend['bbox'][2] >= plate_w - max(4, int(0.04 * plate_w))) and cend['area'] < 0.45 * med_a2:
                line2_sorted = line2_sorted[:-1]
    
    for c in line1_sorted:
        c['line'] = 1
    for c in line2_sorted:
        c['line'] = 2
    
    return line1_sorted + line2_sorted


def extract_and_normalize_char(
    bin_img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    target_size: Tuple[int, int] = (28, 28),
    pad: int = 1,
    char_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Cắt ký tự từ ảnh nhị phân và chuẩn hóa về kích thước 28x28 (chuẩn MNIST/LeNet style).
    Giữ nguyên tỷ lệ ký tự (aspect ratio), chuẩn hóa chiều cao ký tự về ~20px và căn giữa.
    Sử dụng area_resize để chống răng cưa khi downsampling.
    
    Args:
        bin_img: Ảnh nhị phân (chữ là 255, nền là 0).
        bbox: (x, y, w, h).
        target_size: (target_h, target_w) mặc định (28, 28).
        pad: Padding lề bao quanh.
        char_mask: Mặt nạ nhị phân của riêng ký tự đó (để không bị dính nét ký tự bên cạnh).
    Returns:
        np.ndarray: Ảnh ký tự kích thước target_size, uint8 [0, 255].
    """
    from src.preprocessing import area_resize
    x, y, w, h = bbox
    img_h, img_w = bin_img.shape
    
    # Mở rộng nhẹ bbox
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(img_w, x + w + pad)
    y2 = min(img_h, y + h + pad)
    
    if char_mask is not None:
        sub_mask = char_mask[y1:y2, x1:x2]
        crop = np.where(sub_mask, bin_img[y1:y2, x1:x2], 0).astype(np.uint8)
    else:
        crop = bin_img[y1:y2, x1:x2]
        
    ch, cw = crop.shape
    if ch == 0 or cw == 0:
        return np.zeros(target_size, dtype=np.uint8)
        
    # Cắt sát biên chữ thực tế (tight crop foreground)
    fg_y, fg_x = np.nonzero(crop > 50)
    if len(fg_y) > 0:
        cy1, cy2 = np.min(fg_y), np.max(fg_y) + 1
        cx1, cx2 = np.min(fg_x), np.max(fg_x) + 1
        crop = crop[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape
        
    # Chuẩn hóa về target_size (28x28) với chiều cao ký tự chiếm 20px (72%)
    th, tw = target_size
    char_target_h = int(th * 0.72) # 20px cho 28x28
    scale = char_target_h / float(max(ch, 1))
    char_target_w = max(1, min(tw - 4, int(round(cw * scale))))
    
    if scale < 1.0:
        resized = area_resize(crop, char_target_h, char_target_w)
    else:
        resized = bilinear_resize(crop, char_target_h, char_target_w)
    
    square = np.zeros(target_size, dtype=np.uint8)
    offset_y = (th - char_target_h) // 2
    offset_x = (tw - char_target_w) // 2
    square[offset_y:offset_y + char_target_h, offset_x:offset_x + char_target_w] = resized
    return square


def segment_plate_characters(
    plate_img: np.ndarray,
    target_char_size: Tuple[int, int] = (28, 28),
    hint_layout: Optional[str] = None
) -> Dict[str, Any]:
    """
    Quy trình phân đoạn ký tự hoàn chỉnh cho biển số xe:
      1. Nhị phân hóa Otsu
      2. Phát hiện layout biển (1 dòng hay 2 dòng)
      3. Gán nhãn thành phần liên thông CCL (Two-Pass Union-Find)
      4. Lọc các ứng viên ký tự theo hình học
      5. Sắp xếp ký tự theo thứ tự đọc
      6. Cắt và chuẩn hóa từng ký tự về 28x28
    
    Returns:
        dict với:
          'layout': '1_line' hoặc '2_line',
          'binary_plate': np.ndarray,
          'candidates': danh sách dict thông tin ký tự,
          'char_images': danh sách các np.ndarray (28x28),
          'char_boxes': danh sách bbox (x, y, w, h)
    """
    bin_img = prepare_binary_plate(plate_img, hint_layout=hint_layout)
    ph, pw = bin_img.shape
    
    layout = detect_plate_layout((ph, pw), bin_img, hint=hint_layout)
    labeled, stats = connected_components_labeling(bin_img, connectivity=8)
    candidates = filter_character_candidates(stats, ph, pw, layout, bin_img=bin_img)
    
    sorted_candidates = sort_characters(candidates, ph, layout, plate_w=pw)
    
    char_images = []
    char_boxes = []
    
    for c in sorted_candidates:
        bbox = c['bbox']
        if 'labels' in c and len(c['labels']) > 1:
            char_mask = np.isin(labeled, c['labels'])
        elif 'label' in c:
            char_mask = (labeled == c['label'])
        else:
            char_mask = None
        char_img = extract_and_normalize_char(
            bin_img, bbox, target_size=target_char_size, char_mask=char_mask
        )
        char_images.append(char_img)
        char_boxes.append(bbox)
        
    line1_count = sum(1 for c in sorted_candidates if c.get('line') == 1) if layout == '2_line' else None

    return {
        'layout': layout,
        'line1_count': line1_count,
        'binary_plate': bin_img,
        'candidates': sorted_candidates,
        'char_images': char_images,
        'char_boxes': char_boxes
    }
