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
import os
import time
import numpy as np

from src.preprocessing import rgb_to_gray
from src.plate_deskew import deskew_plate
from src.segmentation import segment_plate_characters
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
        classifier_weights: Optional[str] = "models/plate_char_cnn.pth",
        yolo_weights: Optional[str] = "models/best.pt"
    ):
        if yolo_weights and not os.path.exists(yolo_weights):
            yolo_weights = None
        self.detector = PlateDetector(yolo_weights_path=yolo_weights)
        self.recognizer = CharacterRecognizer(model_type=classifier_type, weights_path=classifier_weights)
        
    def process_plate_crop(self, plate_img: np.ndarray, hint_layout: Optional[str] = None) -> Dict[str, Any]:
        """
        Quy trình xử lý trực tiếp trên ảnh biển số đã crop (hoặc ảnh chụp cận cảnh biển số).
        """
        t0 = time.time()
        timing = {}
        
        # Chuẩn hóa kích thước crop về độ phân giải chuẩn (Canonical Plate Scale)
        # Nếu ảnh crop quá lớn (ảnh chụp độ phân giải cao từ điện thoại), co về chiều cao chuẩn
        # bằng thuật toán area_resize (trung bình diện tích) để chống răng cưa và đứt nét mảnh số 1, 7,
        # đồng thời tăng tốc độ phân đoạn CCL từ ~850ms xuống ~15ms (nhanh gấp 30–35 lần).
        orig_h, orig_w = plate_img.shape[:2]
        scale_x, scale_y = 1.0, 1.0
        if orig_h > 180 or orig_w > 500:
            scale = 135.0 / float(orig_h)
            new_h = 135
            new_w = max(40, int(round(orig_w * scale)))
            from src.preprocessing import area_resize
            plate_img = area_resize(plate_img, new_h, new_w)
            scale_x = orig_w / float(new_w)
            scale_y = orig_h / float(new_h)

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
        
        # Tinh chỉnh đặc trưng tô-pô hình thái học (Topological Disambiguation):
        # - Phân định A vs H bằng số lỗ khép kín và độ sâu rãnh đỉnh
        # - Phân định 6 / 8 / 9 bằng số lỗ và vị trí lỗ tương đối
        from src.char_disambiguation import disambiguate_689, disambiguate_ah
        for i, (ch, ch_img, conf, cands) in enumerate(zip(raw_chars, char_images, confidences, top_k_candidates)):
            # 1. Phân định A vs H:
            fixed_ah = disambiguate_ah(ch_img, cands, conf)
            if fixed_ah is not None and fixed_ah != ch:
                raw_chars[i] = fixed_ah
                confidences[i] = max(confidences[i], 0.85)
                top_k_candidates[i] = [(fixed_ah, confidences[i])] + [c for c in cands if c[0] != fixed_ah]
                continue
            # 2. Phân định 6 / 8 / 9:
            fixed_689 = disambiguate_689(ch_img, cands, conf)
            if fixed_689 is not None and fixed_689 != ch:
                raw_chars[i] = fixed_689
                confidences[i] = max(confidences[i], 0.85)
                top_k_candidates[i] = [(fixed_689, confidences[i])] + [c for c in cands if c[0] != fixed_689]
        
        timing['ocr_ms'] = (time.time() - t_start) * 1000.0
        
        # 4. Hậu xử lý theo luật biển số VN
        t_start = time.time()
        rule_res = correct_plate_string(
            raw_chars,
            layout=layout,
            top_k_candidates=top_k_candidates,
            confidences=confidences
        )
        timing['postprocess_ms'] = (time.time() - t_start) * 1000.0
        
        timing['total_ms'] = (time.time() - t0) * 1000.0
        
        # Khôi phục hệ tọa độ char_boxes về kích thước crop gốc nếu có co ảnh
        if scale_x != 1.0 or scale_y != 1.0:
            char_boxes = [
                (int(round(bx * scale_x)), int(round(by * scale_y)),
                 int(round(bw * scale_x)), int(round(bh * scale_y)))
                for bx, by, bw, bh in char_boxes
            ]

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
            'is_reliable': rule_res.get('is_reliable', True),
            'confidence_status': rule_res.get('confidence_status', 'RELIABLE'),
            'timing': timing
        }

    def process_image(self, car_img: np.ndarray) -> List[Dict[str, Any]]:
        """
        Quy trình xử lý hoàn chỉnh từ ảnh toàn cảnh xe hoặc ảnh cận cảnh biển số:
          - Tự động nhận diện chế độ ảnh: Ảnh cận cảnh biển số (Pre-cropped plate) vs Ảnh toàn cảnh xe (Full scene)
          - Với ảnh cận cảnh: Xử lý trực tiếp để tránh YOLO cắt xén nhầm
          - Với ảnh toàn cảnh: Phát hiện biển số bằng YOLOv8 rồi nhận dạng từng biển
        
        Returns:
            Danh sách kết quả cho từng biển số tìm thấy.
        """
        t0 = time.time()
        h_img, w_img = car_img.shape[:2]
        ar_img = w_img / float(max(h_img, 1))
        
        # 1. Cơ chế Tự động Thích ứng Cận cảnh (Smart Close-up Plate Bypass):
        # Tự động nhận diện ảnh chụp cận cảnh biển số (ảnh chụp trên bàn hoặc người dùng tự crop từ điện thoại)
        # dựa trên tỷ lệ khung hình chuẩn biển số VN (biển dài AR ~ 2.4 - 5.5, hoặc biển vuông AR ~ 1.05 - 2.3).
        # Ràng buộc an toàn:
        #   - Nếu ảnh nhỏ (pre-cropped): cho phép bypass khi tách đủ ký tự.
        #   - Nếu ảnh lớn (có thể là ảnh toàn cảnh xe 4:3 hoặc 16:9): CHỈ bypass khi và chỉ khi:
        #       + Tách đủ 7 đến 9 ký tự hợp lệ và đáng tin cậy (is_reliable)
        #       + Độ tin cậy OCR trung bình >= 0.82
        #       + Chiều cao các ký tự đồng đều (std / mean < 0.35)
        #       + Tổng độ rộng các ký tự chiếm >= 35% chiều rộng ảnh (loại trừ cảnh nền vô tình có 7 cụm viền)
        is_plate_ar = (2.4 <= ar_img <= 5.5) or (1.05 <= ar_img <= 2.3)
        if is_plate_ar and (h_img <= 1200 and w_img <= 2400):
            is_small = (h_img <= 260 and w_img <= 550)
            crop_res = self.process_plate_crop(car_img)
            n_chars = len(crop_res.get('char_images', []))
            if 7 <= n_chars <= 9 and crop_res.get('is_reliable', True):
                if is_small:
                    crop_res['detection_box'] = [0, 0, w_img, h_img]
                    crop_res['detection_score'] = 1.0
                    crop_res['crop'] = car_img
                    crop_res['timing']['detection_ms'] = 0.0
                    return [crop_res]
                else:
                    # Ràng buộc nghiêm ngặt cho ảnh lớn để không nhầm cảnh xe 4:3 / 16:9
                    confs = crop_res.get('confidences', [])
                    mean_conf = float(np.mean(confs)) if confs else 0.0
                    c_boxes = crop_res.get('char_boxes', [])
                    c_heights = [b[3] for b in c_boxes]
                    mean_h = float(np.mean(c_heights)) if c_heights else 1.0
                    std_h = float(np.std(c_heights)) if c_heights else 0.0
                    is_uniform = (std_h / max(mean_h, 1e-3) < 0.35)
                    total_char_w = sum(b[2] for b in c_boxes)
                    is_spanning = (total_char_w >= 0.35 * w_img)
                    
                    if mean_conf >= 0.82 and is_uniform and is_spanning:
                        crop_res['detection_box'] = [0, 0, w_img, h_img]
                        crop_res['detection_score'] = 1.0
                        crop_res['crop'] = car_img
                        crop_res['timing']['detection_ms'] = 0.0
                        return [crop_res]

        # 2. Phát hiện biển số trên ảnh xe toàn cảnh bằng YOLOv8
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
