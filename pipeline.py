"""
Module Pipeline đầu cuối (End-to-End Pipeline) nhận diện biển số xe Việt Nam.
Ghép nối toàn bộ các công đoạn:
  Ảnh xe đầu vào
    -> 1. Định vị biển số (Detection)
    -> 2. Cắt vùng biển (Crop)
    -> 3. Tiền xử lý & Nắn thẳng góc nghiêng (Deskew)
    -> 4. Nhị phân hóa Otsu & Phân đoạn ký tự (Segmentation)
    -> 5. Nhận diện từng ký tự bằng CNN / NumPy MLP (OCR)
    -> 6. Hậu xử lý theo luật biển số xe Việt Nam (Rule-based Postprocessing)
    -> Chuỗi biển số chuẩn hóa (Output)
"""

from typing import Dict, Any, List, Optional
import time
import numpy as np

from src.preprocessing import rgb_to_gray
from src.plate_deskew import deskew_plate
from src.segmentation import segment_plate_characters
from src.char_disambiguation import disambiguate_689
from src.char_classifier import CharacterRecognizer
from src.rule_postprocess import correct_plate_string
from src.plate_detector import PlateDetector


class VietnameseLicensePlatePipeline:
    """
    Hệ thống nhận diện biển số xe Việt Nam hoàn chỉnh.
    Hỗ trợ cả biển ô tô (1 dòng) và biển xe máy / ô tô vuông (2 dòng).
    """
    def __init__(
        self,
        classifier_type: str = "pytorch",
        classifier_weights: Optional[str] = None,
        yolo_weights: Optional[str] = None
    ):
        self.detector = PlateDetector(yolo_weights_path=yolo_weights)
        self.recognizer = CharacterRecognizer(model_type=classifier_type, weights_path=classifier_weights)
        
    def process_plate_crop(self, plate_img: np.ndarray, hint_layout: Optional[str] = None) -> Dict[str, Any]:
        """
        Quy trình xử lý trực tiếp trên ảnh biển số đã crop (hoặc ảnh chụp cận cảnh biển số).
        """
        t0 = time.time()
        timing = {}
        
        # 1. Nắn thẳng góc nghiêng (Deskew)
        t_start = time.time()
        straight_plate, skew_angle = deskew_plate(plate_img)
        timing['deskew_ms'] = (time.time() - t_start) * 1000.0
        
        # 2. Phân đoạn ký tự (Segmentation)
        t_start = time.time()
        seg_result = segment_plate_characters(straight_plate, target_char_size=(28, 28), hint_layout=hint_layout)
        
        # Cơ chế thích nghi: nếu sau nắn thẳng (deskew) bị mất ký tự (< 6 ký tự),
        # thử phân đoạn trực tiếp trên ảnh gốc chưa xoay
        if len(seg_result['char_images']) < 6:
            seg_raw = segment_plate_characters(plate_img, target_char_size=(28, 28), hint_layout=hint_layout)
            if len(seg_raw['char_images']) > len(seg_result['char_images']):
                seg_result = seg_raw
                straight_plate = plate_img
                skew_angle = 0.0

        # Dual-path confidence: với biển 1 dòng rộng (AR > 2.0) và góc nghiêng lớn (> 3°),
        # so sánh confidence OCR giữa ảnh nắn thẳng và ảnh gốc — chọn kết quả tin cậy hơn
        h_plate, w_plate = plate_img.shape[:2]
        plate_ar = w_plate / max(h_plate, 1)
        if abs(skew_angle) > 3.0 and plate_ar > 2.0:
            seg_raw_dp = segment_plate_characters(plate_img, target_char_size=(28, 28), hint_layout=hint_layout)
            preds_raw_dp = self.recognizer.predict_batch(seg_raw_dp['char_images'])
            preds_dsk_dp = self.recognizer.predict_batch(seg_result['char_images'])
            conf_raw = sum(c for _, c in preds_raw_dp) / max(len(preds_raw_dp), 1)
            conf_dsk = sum(c for _, c in preds_dsk_dp) / max(len(preds_dsk_dp), 1)
            # Thưởng thêm cho số ký tự hợp lệ (7-9 ký tự là chuẩn biển VN)
            n_raw = len(seg_raw_dp['char_images'])
            n_dsk = len(seg_result['char_images'])
            score_raw = conf_raw * (1.1 if 7 <= n_raw <= 9 else 0.8)
            score_dsk = conf_dsk * (1.1 if 7 <= n_dsk <= 9 else 0.8)
            if score_raw > score_dsk:
                seg_result = seg_raw_dp
                straight_plate = plate_img
                skew_angle = 0.0
                
        char_images = seg_result['char_images']
        char_boxes = seg_result['char_boxes']
        layout = seg_result['layout']
        binary_plate = seg_result['binary_plate']
        timing['segmentation_ms'] = (time.time() - t_start) * 1000.0
        
        # 3. Nhận dạng ký tự (OCR Probabilistic & N-Best Top-K)
        t_start = time.time()
        all_probs, top_k_candidates = self.recognizer.predict_batch_probs(char_images, top_k=3)
        raw_chars = [cands[0][0] for cands in top_k_candidates]
        confidences = [cands[0][1] for cands in top_k_candidates]
        
        # Tinh chỉnh đặc trưng hình thái học (Topological & Structural Disambiguation):
        # 1. Ký tự sê-ri ở vị trí chữ cái (index 2 ở biển 2 dòng, hoặc 2..3 ở biển 1 dòng):
        topology_fixes = []  # (vị trí, ký tự mạng đoán, ký tự sau khi sửa) cho cặp 6/8/9
        for i, (ch, ch_img, conf) in enumerate(zip(raw_chars, char_images, confidences)):
            # Vị trí chữ cái hợp lệ:
            #   - Biển 2 dòng: pos 2 bắt buộc là chữ
            #   - Biển 1 dòng: pos 2 bắt buộc là chữ; pos 3 chỉ là chữ cái nếu CNN top-1 là chữ cái
            #     VÀ confidence < 0.97 (tránh override khi CNN rất chắc chắn với chữ số)
            is_letter_pos = False
            if layout == '2_line':
                is_letter_pos = (i == 2)
            else:
                if i == 2:
                    is_letter_pos = True
                elif i == 3 and len(raw_chars) >= 8:
                    # Chỉ kiểm tra morphology tại pos 3 khi CNN predict là chữ cái
                    # hoặc ambiguous (B/8, 0/D/O/Q) nhưng confidence < 0.97
                    is_ambiguous_letter = ch.isalpha() or (ch in ['8', '0'] and conf < 0.97)
                    is_letter_pos = is_ambiguous_letter
            if is_letter_pos:
                right_mid = np.sum(ch_img[9:17, 18:27] > 50)
                mid_bar = np.sum(ch_img[12:16, 12:20] > 50)
                if ch in ['0', 'D', 'O', 'Q']:
                    if mid_bar >= 7:
                        raw_chars[i] = 'E'
                    elif right_mid <= 2:
                        raw_chars[i] = 'C'
                elif ch in ['B', '8', '9', 'P']:
                    top_right_loop = np.sum(ch_img[6:12, 17:25] > 50)
                    if top_right_loop <= 2:
                        raw_chars[i] = 'E'
                    else:
                        raw_chars[i] = 'B'
            else:
                # 2. Vị trí bắt buộc là chữ số:
                # 2a. Cặp 6/8/9: đếm số lỗ khép kín và vị trí lỗ (CCL trên nền).
                #     Chỉ can thiệp khi mạng không chắc chắn và kết quả nằm trong top-2.
                fixed = disambiguate_689(ch_img, top_k_candidates[i], conf)
                if fixed is not None:
                    if fixed != ch:
                        topology_fixes.append((i, ch, fixed))
                    raw_chars[i] = fixed
                    continue
                if ch in ['2', 'Z']:
                    bottom_base = np.sum(ch_img[21:26, 6:22] > 50)
                    top_bar = np.sum(ch_img[4:9, :] > 50)
                    if bottom_base < 3 and top_bar >= 8:
                        raw_chars[i] = '7'
                elif ch in ['9', 'P']:
                    bottom_tail = np.sum(ch_img[18:24, 12:22] > 50)
                    neck_right  = np.sum(ch_img[9:14, 14:24] > 50)
                    mid_left    = np.sum(ch_img[9:14, 4:14] > 50)
                    top_right_loop = np.sum(ch_img[5:12, 17:25] > 50)
                    bot_left_loop  = np.sum(ch_img[17:24, 4:13] > 50)
                    if bottom_tail < 5 or (neck_right <= 4 and mid_left >= 10):
                        raw_chars[i] = '5'
                    elif top_right_loop <= 3 and bot_left_loop >= 8:
                        # Vòng trên mở, nửa dưới bên trái đóng vòng kín -> Đây là số 6!
                        raw_chars[i] = '6'
                elif ch in ['8', 'B']:
                    bot_right = np.sum(ch_img[20:26, 17:26] > 50)
                    bot_left  = np.sum(ch_img[20:26, 4:14] > 50)
                    top_right_loop = np.sum(ch_img[4:12, 17:26] > 50)
                    if conf < 0.80 and bot_right <= 1 and bot_left >= 8:
                        raw_chars[i] = '9'
                    elif conf < 0.90 and top_right_loop <= 2:
                        raw_chars[i] = '6'
                elif ch == '6':
                    top_right_loop = np.sum(ch_img[4:12, 17:26] > 50)
                    top_hole = np.sum(ch_img[6:10, 11:17] > 50)
                    if top_right_loop >= 9 and top_hole <= 4:
                        # Vòng trên đóng kín và có khoang rỗng ở giữa -> Đây là số 8!
                        raw_chars[i] = '8'
                    
        timing['ocr_ms'] = (time.time() - t_start) * 1000.0
        
        # 4. Hậu xử lý theo luật biển số VN kết hợp Sequence Consensus Prior
        t_start = time.time()
        rule_res = correct_plate_string(
            raw_chars,
            layout=layout,
            top_k_candidates=top_k_candidates,
            confidences=confidences
        )
        timing['postprocess_ms'] = (time.time() - t_start) * 1000.0
        
        timing['total_ms'] = (time.time() - t0) * 1000.0
        
        return {
            'layout': layout,
            'skew_angle': skew_angle,
            'straight_plate': straight_plate,
            'binary_plate': binary_plate,
            'char_boxes': char_boxes,
            'char_images': char_images,
            'raw_chars': raw_chars,
            'confidences': confidences,
            'top_k_candidates': top_k_candidates,
            'raw_text': rule_res['raw_text'],
            'corrected_text': rule_res['corrected_text'],
            'formatted_text': rule_res['formatted_text'],
            'province': rule_res['province'],
            'corrections': rule_res['corrections'],
            'topology_fixes': topology_fixes,
            'timing': timing
        }

    def process_image(self, car_img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Quy trình xử lý hoàn chỉnh từ ảnh toàn cảnh xe:
          - Phát hiện tất cả các biển số trong ảnh
          - Chạy quy trình nhận dạng cho từng biển số
        
        Returns:
            Danh sách kết quả cho từng biển số tìm thấy.
        """
        t0 = time.time()
        
        # 1. Phát hiện biển số
        t_detect = time.time()
        detected_plates = self.detector.detect_plates(car_img)
        dt_detect = (time.time() - t_detect) * 1000.0
        
        results = []
        for det in detected_plates:
            box = det['box']
            x1, y1, x2, y2 = box
            
            # Đảm bảo biên hợp lệ
            h, w = car_img.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            crop = car_img[y1:y2, x1:x2]
            if crop.shape[0] < 10 or crop.shape[1] < 10:
                continue
                
            plate_res = self.process_plate_crop(crop, hint_layout=det.get('type'))
            plate_res['detection_box'] = box
            plate_res['detection_score'] = det.get('score', 1.0)
            plate_res['crop'] = crop
            plate_res['timing']['detection_ms'] = dt_detect
            plate_res['timing']['total_ms'] += dt_detect
            
            results.append(plate_res)
        
        # Fallback: CHỈ khi detector không phát hiện được biển nào
        # VÀ ảnh đầu vào là ảnh cận cảnh (pre-cropped plate), không phải ảnh toàn cảnh xe
        if len(results) == 0:
            h_img, w_img = car_img.shape[:2]
            ar_img = w_img / float(max(h_img, 1))
            # Điều kiện là ảnh cận cảnh: kích thước nhỏ hoặc tỉ lệ khung hình chuẩn biển số
            is_closeup = (h_img <= 260 and w_img <= 550) or (1.2 <= ar_img <= 6.5 and h_img <= 320)
            if is_closeup:
                fallback_res = self.process_plate_crop(car_img)
                if len(fallback_res['char_images']) > 0:
                    fallback_res['detection_box'] = [0, 0, w_img, h_img]
                    fallback_res['detection_score'] = 1.0
                    fallback_res['crop'] = car_img
                    fallback_res['timing']['detection_ms'] = dt_detect
                    fallback_res['timing']['total_ms'] += dt_detect
                    results = [fallback_res]
            
        return results
