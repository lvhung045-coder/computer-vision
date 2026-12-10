"""
Module phát hiện và định vị biển số xe (Plate Detection & Localization).
Cung cấp 2 cơ chế:
  1. ClassicalPlateDetector: Thuật toán phát hiện biển số dựa trên xử lý ảnh cổ điển
     (Sobel đạo hàm dọc + Morphological Close + Connected Components + Tỷ lệ khung hình)
     - Cài đặt 100% bằng NumPy thuần.
     - Phương án dự phòng và minh chứng thuật toán xử lý ảnh vững chắc khi giảng viên vấn đáp!
  2. YOLOPlateDetector: Giao tiếp với mô hình Deep Learning YOLO (Ultralytics / PyTorch)
     và kết hợp hàm NMS tự cài đặt.
"""

from typing import List, Tuple, Dict, Any, Optional
import os
import numpy as np
from src.preprocessing import rgb_to_gray, gaussian_blur, convolve2d
from src.binarization import otsu_threshold
from src.morphology import closing, create_structuring_element
from src.segmentation import connected_components_labeling
from src.yolo_postprocess import non_maximum_suppression


class ClassicalPlateDetector:
    """
    Bộ phát hiện biển số cổ điển hoàn toàn bằng NumPy:
      Nguyên lý: Biển số xe có mật độ biên dọc (vertical edges) rất dày đặc do các ký tự chữ/số.
      Quy trình:
        1. Ảnh xám -> Lọc Gaussian khử nhiễu
        2. Bộ lọc Sobel đạo hàm bậc nhất theo phương X (Sobel-X)
        3. Phân ngưỡng Otsu lấy các vùng có gradient mạnh
        4. Phép đóng hình thái học (Closing) với SE hình chữ nhật ngang để hàn gắn các nét chữ
           thành một khối bao biển số (Plate Blob)
        5. Gán nhãn thành phần liên thông (CCL)
        6. Lọc các khối ứng viên theo tỷ lệ khung hình VN:
           - Biển dài: AR ~ 3.0 - 5.5
           - Biển vuông/2 dòng: AR ~ 1.1 - 2.0
        7. Áp dụng Non-Maximum Suppression (NMS) tự cài để lọc box trùng lặp.
    """
    def __init__(
        self,
        min_aspect_ratio: float = 1.1,
        max_aspect_ratio: float = 7.8,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.45
    ):
        self.min_ar = min_aspect_ratio
        self.max_ar = max_aspect_ratio
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        
        # Kernel Sobel đạo hàm dọc (tìm biên đứng)
        self.sobel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=np.float32)

    def detect(self, img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Phát hiện tọa độ biển số trên ảnh xe.
        
        Args:
            img: Ảnh RGB hoặc Grayscale.
        Returns:
            Danh sách dict các biển số phát hiện được:
            [{ 'box': [x1, y1, x2, y2], 'score': float, 'type': '1_line'/'2_line' }]
        """
        h, w = img.shape[:2]
        total_area = float(h * w)
        
        gray = rgb_to_gray(img) if img.ndim == 3 else img
        blurred = gaussian_blur(gray, ksize=5, sigma=1.0)
        
        # 1. Tính gradient theo phương đứng bằng Sobel-X
        grad_x = np.abs(convolve2d(blurred, self.sobel_x, padding="reflect"))
        grad_x = np.clip(grad_x, 0, 255).astype(np.uint8)
        
        # 2. Nhị phân hóa Otsu trên ảnh gradient
        _, bin_edges = otsu_threshold(grad_x, invert=False)
        
        # 3. Phép đóng hình thái học với SE chữ nhật ngang để nối các chữ lại thành 1 khối biển số
        # Chiều rộng SE đủ lớn để bắc cầu qua khoảng trống giữa các cụm ký tự
        se_w = max(23, int(w * 0.065))
        if se_w % 2 == 0: se_w += 1
        se_h = max(5, int(h * 0.015))
        if se_h % 2 == 0: se_h += 1
        se = create_structuring_element(shape="rect", size=(se_h, se_w))
        closed = closing(bin_edges, se)
        
        # 4. Gán nhãn thành phần liên thông
        _, stats = connected_components_labeling(closed, connectivity=8)
        
        candidate_boxes = []
        candidate_scores = []
        candidate_types = []
        
        for comp in stats:
            x, y, bw, bh = comp['bbox']
            area = bw * bh
            area_ratio = area / total_area
            
            # Lọc diện tích
            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue
                
            ar = bw / float(max(bh, 1))
            
            # Lọc tỷ lệ khung hình
            if not (self.min_ar <= ar <= self.max_ar):
                continue
                
            # Đánh giá điểm tin cậy dựa trên mật độ pixel biên và hình dạng
            fill_ratio = comp['area'] / float(max(area, 1))
            if fill_ratio < 0.25 or fill_ratio > 0.95:
                continue
                
            # Phân loại sơ bộ 1 dòng vs 2 dòng
            plate_type = '1_line' if ar > 2.4 else '2_line'
            
            # Tính score: ưu tiên vùng có tỷ lệ lấp đầy chuẩn và diện tích hợp lý
            score = float(fill_ratio * (1.0 - abs(ar - 3.5) / 5.0) if plate_type == '1_line' else fill_ratio * (1.0 - abs(ar - 1.4) / 3.0))
            score = max(0.1, min(score, 0.99))
            
            # Thêm lề padding nhẹ xung quanh để lấy trọn viền và các ký tự biên
            pad_x = int(bw * 0.08)
            pad_y = int(bh * 0.35) if (plate_type == '1_line' and ar > 4.5) else int(bh * 0.15)
            bx1 = max(0, x - pad_x)
            by1 = max(0, y - pad_y)
            bx2 = min(w, x + bw + pad_x)
            by2 = min(h, y + bh + pad_y)
            
            # Box [x1, y1, x2, y2]
            candidate_boxes.append([bx1, by1, bx2, by2])
            candidate_scores.append(score)
            candidate_types.append(plate_type)
            
        if len(candidate_boxes) == 0:
            # Fallback nếu không tìm thấy: nếu ảnh đầu vào đã là ảnh chụp cận cảnh biển số
            # thì coi toàn bộ ảnh là biển số!
            ar_img = w / float(max(h, 1))
            if self.min_ar <= ar_img <= self.max_ar:
                return [{
                    'box': [0, 0, w, h],
                    'score': 1.0,
                    'type': '1_line' if ar_img > 2.4 else '2_line'
                }]
            return []
            
        # 5. Áp dụng NMS tự cài để loại các box trùng lặp
        boxes_np = np.array(candidate_boxes, dtype=np.float32)
        scores_np = np.array(candidate_scores, dtype=np.float32)
        
        keep_indices = non_maximum_suppression(boxes_np, scores_np, iou_threshold=0.3, score_threshold=0.1)
        
        results = []
        for idx in keep_indices:
            results.append({
                'box': candidate_boxes[idx],
                'score': candidate_scores[idx],
                'type': candidate_types[idx]
            })
            
        return results


class PlateDetector:
    """
    Bộ điều phối phát hiện biển số tổng hợp:
      - Tự động kiểm tra nếu có YOLO model (Ultralytics / TorchScript)
      - Nếu không có weights, tự động dùng ClassicalPlateDetector (NumPy thuần)
    """
    def __init__(self, yolo_weights_path: Optional[str] = None):
        self.classical = ClassicalPlateDetector()
        self.yolo_model = None
        
        if yolo_weights_path and os.path.exists(yolo_weights_path):
            try:
                # Workaround: Ultralytics đọc settings.json có thể lỗi quyền truy cập
                # → Trỏ YOLO_CONFIG_DIR sang thư mục tạm để tránh PermissionError
                import tempfile
                _orig_env = os.environ.get('YOLO_CONFIG_DIR')
                os.environ['YOLO_CONFIG_DIR'] = tempfile.mkdtemp(prefix='yolo_cfg_')
                try:
                    from ultralytics import YOLO
                    self.yolo_model = YOLO(yolo_weights_path)
                finally:
                    if _orig_env is None:
                        os.environ.pop('YOLO_CONFIG_DIR', None)
                    else:
                        os.environ['YOLO_CONFIG_DIR'] = _orig_env
            except Exception as e:
                import warnings
                warnings.warn(f"Không load được YOLO model: {e}. Dùng Classical detector.")
                self.yolo_model = None
                
    def detect_plates(self, img: np.ndarray, include_low_conf: bool = False) -> List[Dict[str, Any]]:
        if self.yolo_model is not None:
            yolo_conf = 0.10 if include_low_conf else 0.25
            results = self.yolo_model(img, conf=yolo_conf, verbose=False)
            boxes = []
            scores = []
            types = []
            for r in results:
                names = getattr(r, 'names', {})
                for b in r.boxes:
                    cls_id = int(b.cls[0].cpu().numpy())
                    cls_name = str(names.get(cls_id, "")).lower()
                    conf = float(b.conf[0].cpu().numpy())
                    
                    # Kiểm tra nếu là lớp biển số
                    is_plate = False
                    if "plate" in cls_name:
                        is_plate = True
                    elif cls_id in [20, 21]:
                        is_plate = True
                    elif len(names) <= 2:
                        is_plate = True
                        
                    if is_plate:
                        coords = b.xyxy[0].cpu().numpy().tolist()
                        boxes.append(coords)
                        scores.append(conf)
                        if len(names) <= 1:
                            p_type = None
                        else:
                            p_type = '2_line' if ('2' in cls_name or cls_id == 21) else '1_line'
                        types.append(p_type)
                        
            if len(boxes) > 0:
                boxes_np = np.array(boxes, dtype=np.float32)
                scores_np = np.array(scores, dtype=np.float32)
                # Áp dụng NMS với ngưỡng IoU = 0.38 kết hợp lọc tỷ lệ bao phủ lọt lòng (IoMIN = 0.55)
                # để triệt tiêu hoàn toàn các box ảo bị lệch ngang / dính hốc cản xe.
                # Khi bật include_low_conf=True: giữ thêm ứng viên tầng 2 (0.10 <= score < 0.30)
                # để pipeline tự kiểm chứng nghiêm ngặt qua Cổng chất lượng + OCR.
                nms_min_score = 0.10 if include_low_conf else 0.30
                keep = non_maximum_suppression(
                    boxes_np, scores_np,
                    iou_threshold=0.38,
                    score_threshold=nms_min_score,
                    iomin_threshold=0.55
                )
                out = []
                img_h, img_w = img.shape[:2]
                for k in keep:
                    bx = [int(v) for v in boxes[k]]
                    bw = bx[2] - bx[0]
                    bh = bx[3] - bx[1]
                    # Mở rộng nhẹ 4% chiều rộng và 5% chiều cao (có kẹp biên ảnh) để tránh cắt mất nét chữ ở mép
                    pad_x = max(2, int(bw * 0.04))
                    pad_y = max(2, int(bh * 0.05))
                    bx_padded = [
                        max(0, bx[0] - pad_x),
                        max(0, bx[1] - pad_y),
                        min(img_w, bx[2] + pad_x),
                        min(img_h, bx[3] + pad_y)
                    ]
                    out.append({
                        'box': bx_padded,
                        'score': scores[k],
                        'type': types[k],
                        'tier': 1 if scores[k] >= 0.30 else 2
                    })
                return self._merge_stacked_plate_boxes(out, img.shape[:2])
            # Khi đã nạp YOLOv8n và mô hình xác nhận không có biển số trong ảnh (ảnh nền),
            # trả về rỗng ngay để tránh bộ lọc Sobel cổ điển khoanh nhầm mảng nền tạo biển ma.
            return []
                
        # Dùng bộ phát hiện cổ điển thuần NumPy (chỉ khi không có weights YOLO)
        raw_classical = self.classical.detect(img)
        for d in raw_classical:
            d['tier'] = 1
        return self._merge_stacked_plate_boxes(raw_classical, img.shape[:2])

    @staticmethod
    def _merge_stacked_plate_boxes(detections: List[Dict[str, Any]], img_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Tự động hợp nhất 2 bounding box bị chia cắt theo trục dọc (Vertical Stacked Boxes Merging).
        Xảy ra khi YOLO nhận nhầm dòng 1 và dòng 2 của biển vuông/2 dòng thành 2 biển số riêng biệt.
        """
        if len(detections) < 2:
            return detections
            
        img_h, img_w = img_shape
        merged = []
        used = set()
        for i in range(len(detections)):
            if i in used:
                continue
            d1 = detections[i]
            b1 = d1['box']
            w1 = b1[2] - b1[0]
            h1 = b1[3] - b1[1]
            matched = False
            for j in range(i + 1, len(detections)):
                if j in used:
                    continue
                d2 = detections[j]
                b2 = d2['box']
                w2 = b2[2] - b2[0]
                h2 = b2[3] - b2[1]
                
                # Độ chồng lấp phương ngang (x-overlap)
                x_left = max(b1[0], b2[0])
                x_right = min(b1[2], b2[2])
                x_ol = max(0, x_right - x_left)
                min_w = min(w1, w2)
                
                # Khoảng cách thẳng đứng giữa 2 box
                y_top = min(b1[1], b2[1])
                y_bot = max(b1[3], b2[3])
                comb_h = y_bot - y_top
                comb_w = max(b1[2], b2[2]) - min(b1[0], b2[0])
                comb_ar = comb_w / float(max(comb_h, 1))
                
                v_gap = max(0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
                
                # Điều kiện hợp nhất thành biển 2 dòng:
                # 1. CẢ HAI khung con đều phải có dáng dẹt 1 dòng (w/h >= 1.8) và độ rộng tương đương
                #    (tránh gộp nhầm biển vuông hoàn chỉnh với tem/logo ở phía trên nó)
                # 2. Hai box xếp chồng nhau trên dưới (x-overlap >= 55%)
                # 3. Khoảng cách dọc gần nhau (v_gap <= 40% tổng chiều cao 2 box)
                # 4. Tỷ lệ khung hình tổng thể hợp thành biển 2 dòng (0.95 <= comb_ar <= 2.3)
                ar1 = w1 / float(max(h1, 1))
                ar2 = w2 / float(max(h2, 1))
                w_ratio = w1 / float(max(w2, 1))
                both_flat_strips = (ar1 >= 1.8 and ar2 >= 1.8 and 0.65 <= w_ratio <= 1.55)
                if both_flat_strips and min_w > 0 and (x_ol / float(min_w) >= 0.55) and (v_gap <= 0.40 * (h1 + h2)) and (0.95 <= comb_ar <= 2.3):
                    pad_x = max(2, int(comb_w * 0.03))
                    pad_y = max(2, int(comb_h * 0.03))
                    comb_box = [
                        max(0, min(b1[0], b2[0]) - pad_x),
                        max(0, y_top - pad_y),
                        min(img_w, max(b1[2], b2[2]) + pad_x),
                        min(img_h, y_bot + pad_y)
                    ]
                    comb_score = max(d1['score'], d2['score'])
                    merged.append({
                        'box': comb_box,
                        'score': comb_score,
                        'type': '2_line',
                        'tier': min(d1.get('tier', 1), d2.get('tier', 1))
                    })
                    used.add(i)
                    used.add(j)
                    matched = True
                    break
            if not matched:
                merged.append(d1)
                used.add(i)
        return merged
