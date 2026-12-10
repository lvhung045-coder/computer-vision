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
        self.classifier_type = classifier_type
        self.detector = PlateDetector(yolo_weights_path=yolo_weights)
        self.fast_ocr = None
        self.recognizer = None

        if classifier_type in ("fast_ocr", "hybrid"):
            try:
                from fast_plate_ocr import LicensePlateRecognizer
                self.fast_ocr = LicensePlateRecognizer("cct-s-v1-global-model")
            except Exception as e:
                import warnings
                warnings.warn(f"Không nạp được fast-plate-ocr ({e}), chuyển về PyTorch CNN.")
                self.classifier_type = "pytorch"

        if self.classifier_type in ("pytorch", "numpy", "hybrid"):
            rec_type = "numpy" if self.classifier_type == "numpy" else "pytorch"
            rec_weights = classifier_weights
            if self.classifier_type == "hybrid" and not rec_weights:
                rec_weights = "models/plate_char_cnn.pth"
            self.recognizer = CharacterRecognizer(model_type=rec_type, weights_path=rec_weights)

    @staticmethod
    def assess_plate_quality(plate_img: np.ndarray) -> Dict[str, Any]:
        """
        Cổng kiểm định chất lượng vùng biển số đầu vào (Input Quality Gate — 100% NumPy thuần).
        Ngăn chặn việc chạy OCR "đoán bừa" trên các vùng biển quá nhỏ, bị cắt cụt mép ảnh,
        quá mờ nhòe hoặc thiếu tương phản nghiêm trọng.
        """
        from src.preprocessing import area_resize, bilinear_resize

        h, w = plate_img.shape[:2]
        ar = w / float(max(h, 1))
        gray = rgb_to_gray(plate_img) if plate_img.ndim == 3 else plate_img
        contrast = float(np.std(gray.astype(np.float32)))

        # Tính độ sắc nét bất biến tỷ lệ (Scale-Invariant Laplacian Variance ở chiều cao chuẩn 48 px)
        ref_h = 48
        ref_w = max(16, min(260, int(round(w * (ref_h / float(max(h, 1)))))))
        if h > ref_h:
            g_ref = area_resize(gray, ref_h, ref_w).astype(np.float32)
        elif h < ref_h:
            g_ref = bilinear_resize(gray, ref_h, ref_w).astype(np.float32)
        else:
            g_ref = gray.astype(np.float32)
        lap = (
            4.0 * g_ref[1:-1, 1:-1]
            - g_ref[:-2, 1:-1]
            - g_ref[2:, 1:-1]
            - g_ref[1:-1, :-2]
            - g_ref[1:-1, 2:]
        )
        sharpness = float(np.var(lap)) if lap.size > 0 else 0.0

        reasons = []
        if ar < 0.78:
            reasons.append(f"Biển bị cắt cụt mép ảnh hoặc góc nhìn quá lệch ({w}×{h} px)")
        elif ar < 2.2:
            if h < 24 or w < 30:
                reasons.append(f"Biển 2 dòng quá nhỏ để đọc ({w}×{h} px, cần tối thiểu 30×24 px)")
        else:
            if h < 16 or w < 55:
                reasons.append(f"Biển 1 dòng quá nhỏ để đọc ({w}×{h} px, cần tối thiểu 55×16 px)")

        if contrast < 12.0:
            reasons.append(f"Thiếu tương phản nghiêm trọng (std={contrast:.1f})")
        if sharpness < 85.0:
            reasons.append(f"Ảnh quá mờ nhòe (độ nét Laplacian={sharpness:.1f} < 85)")

        return {
            'passed': len(reasons) == 0,
            'reason': "; ".join(reasons) if reasons else "Đạt chuẩn",
            'size': (w, h),
            'aspect_ratio': ar,
            'contrast': contrast,
            'sharpness': sharpness,
        }

    def _run_fast_ocr_crop(
        self,
        plate_img: np.ndarray,
        hint_layout: Optional[str],
        quality_info: Dict[str, Any],
        t0: float
    ) -> Dict[str, Any]:
        """
        Đọc trực tiếp nguyên biển bằng Segmentation-Free OCR (CCT-S-v1 ONNX),
        sau đó phân loại bố cục 1/2 dòng thuần NumPy và chạy bộ luật Thông tư 24/2023/TT-BCA.
        """
        from src.binarization import otsu_threshold
        from src.segmentation import clear_border_artifacts, detect_plate_layout

        timing = {'deskew_ms': 0.0, 'segmentation_ms': 0.0, 'ocr_ms': 0.0, 'postprocess_ms': 0.0}
        orig_h, orig_w = plate_img.shape[:2]
        rgb_in = plate_img if (plate_img.ndim == 3 and plate_img.shape[2] == 3) else np.stack([plate_img] * 3, axis=-1)

        t_ocr = time.time()
        preds = self.fast_ocr.run(rgb_in, return_confidence=True)
        timing['ocr_ms'] = (time.time() - t_ocr) * 1000.0

        raw_chars: List[str] = []
        confidences: List[float] = []
        if preds:
            pred = preds[0]
            plate_raw = str(getattr(pred, 'plate', '')).upper()
            probs_arr = getattr(pred, 'char_probs', None)
            for idx_c, ch in enumerate(plate_raw):
                if ch.isalnum():
                    raw_chars.append(ch)
                    if probs_arr is not None and idx_c < len(probs_arr):
                        confidences.append(float(probs_arr[idx_c]))
                    else:
                        confidences.append(0.90)

        top_k_candidates = [[(ch, cf)] for ch, cf in zip(raw_chars, confidences)]

        # Phân loại bố cục (1_line vs 2_line) và ước lượng số ký tự dòng 1 (3 vs 4) cho biển 2 dòng 8 ký tự
        # bằng ảnh nhị phân đã bóc viền (thuần NumPy)
        g_tmp = rgb_to_gray(plate_img) if plate_img.ndim == 3 else plate_img
        _, b_tmp = otsu_threshold(g_tmp, invert=True)
        if float(np.mean(b_tmp > 0)) > 0.55:
            b_tmp = (255 - b_tmp).astype(np.uint8)
        b_clean = clear_border_artifacts(b_tmp)

        if hint_layout in ('1_line', '2_line'):
            layout = hint_layout
        else:
            layout = detect_plate_layout((orig_h, orig_w), b_clean, hint=None)

        line1_count = None
        if layout == '2_line' and len(raw_chars) == 8:
            bh_t, bw_t = b_clean.shape
            top_band = b_clean[int(0.10 * bh_t):int(0.48 * bh_t), int(0.06 * bw_t):int(0.94 * bw_t)]
            bot_band = b_clean[int(0.52 * bh_t):int(0.90 * bh_t), int(0.06 * bw_t):int(0.94 * bw_t)]
            ink_top = float(np.sum(top_band > 0))
            ink_bot = float(np.sum(bot_band > 0))
            if len(raw_chars) >= 4 and raw_chars[3] == '0':
                line1_count = 3
            elif ink_bot > 0 and (ink_top / ink_bot) >= 0.84:
                line1_count = 4
            else:
                line1_count = 3

        t_pp = time.time()
        rule_res = correct_plate_string(
            raw_chars,
            layout=layout,
            top_k_candidates=top_k_candidates,
            confidences=confidences,
            line1_count=line1_count
        )
        timing['postprocess_ms'] = (time.time() - t_pp) * 1000.0
        timing['total_ms'] = (time.time() - t0) * 1000.0

        return {
            'layout': layout,
            'ocr_mode': 'segmentation_free',
            'ocr_stage': 'tier2_direct',
            'skew_angle': 0.0,
            'straight_plate': plate_img,
            'binary_plate': b_clean,
            'char_boxes': [],
            'char_images': [],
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
            'mutation_count': rule_res.get('mutation_count', 0),
            'quality_info': quality_info,
            'timing': timing
        }

    def process_plate_crop(
        self,
        plate_img: np.ndarray,
        hint_layout: Optional[str] = None,
        enforce_quality_gate: bool = False
    ) -> Dict[str, Any]:
        """
        Quy trình xử lý trực tiếp trên ảnh biển số đã crop (hoặc ảnh chụp cận cảnh biển số).
        """
        t0 = time.time()
        timing = {'deskew_ms': 0.0, 'segmentation_ms': 0.0, 'ocr_ms': 0.0, 'postprocess_ms': 0.0}
        quality_info = self.assess_plate_quality(plate_img)

        if enforce_quality_gate and not quality_info['passed']:
            timing['total_ms'] = (time.time() - t0) * 1000.0
            gray_fallback = rgb_to_gray(plate_img) if plate_img.ndim == 3 else plate_img
            return {
                'layout': '2_line' if quality_info['aspect_ratio'] < 2.2 else '1_line',
                'ocr_mode': 'segmentation_free' if self.classifier_type == 'fast_ocr' else 'ccl_char',
                'ocr_stage': 'blocked_quality',
                'skew_angle': 0.0,
                'straight_plate': plate_img,
                'binary_plate': np.zeros(gray_fallback.shape[:2], dtype=np.uint8),
                'char_boxes': [],
                'char_images': [],
                'raw_chars': [],
                'confidences': [],
                'top_k_candidates': [],
                'raw_text': '',
                'corrected_text': '',
                'formatted_text': 'Không đủ chất lượng để nhận dạng',
                'province': 'Không đủ chất lượng ảnh',
                'corrections': [f"Cổng chất lượng ảnh từ chối xử lý để tránh đoán sai: {quality_info['reason']}"],
                'is_reliable': False,
                'confidence_status': 'LOW_QUALITY_CROP',
                'mutation_count': 0,
                'quality_info': quality_info,
                'timing': timing
            }

        # Chế độ đọc trực tiếp toàn phần (Segmentation-Free OCR)
        if self.classifier_type == "fast_ocr" and self.fast_ocr is not None:
            return self._run_fast_ocr_crop(plate_img, hint_layout, quality_info, t0)

        # Lưu ảnh gốc để Tầng 2 Hybrid (nếu cần) đọc trực tiếp trên độ phân giải gốc chưa co giãn
        raw_plate_for_tier2 = plate_img
        
        # Chuẩn hóa kích thước crop về dải độ phân giải hợp lý (Canonical Plate Scale: 48–135 px)
        # - Ảnh quá lớn (h > 180 hoặc w > 500): thu nhỏ về 135 px bằng area_resize (chống răng cưa, tăng tốc 30x)
        # - Ảnh quá nhỏ từ xa (18 <= h < 32): phóng nhẹ lên 48 px bằng bilinear_resize để cửa sổ
        #   nhị phân thích nghi hoạt động ổn định; giữ nguyên ảnh cỡ trung bình (32..180 px) để không làm mờ nét.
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
        elif 18 <= orig_h < 32:
            scale = 48.0 / float(orig_h)
            new_h = 48
            new_w = max(40, min(300, int(round(orig_w * scale))))
            from src.preprocessing import bilinear_resize
            plate_img = bilinear_resize(plate_img, new_h, new_w)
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
        
        # Tinh chỉnh đặc trưng tô-pô & hình học (Topological & Structural Disambiguation):
        # - Phân định A vs H bằng số lỗ khép kín và độ mở rãnh đỉnh
        # - Phân định 6 / 8 / 9 bằng số lỗ và vị trí lỗ tương đối
        # - Phân định 1 vs 7 bằng thanh ngang đỉnh và khoảng trống giữa-trái
        from src.char_disambiguation import disambiguate_689, disambiguate_ah, disambiguate_17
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
                continue
            # 3. Phân định 1 vs 7:
            fixed_17 = disambiguate_17(ch_img, cands, conf)
            if fixed_17 is not None and fixed_17 != ch:
                raw_chars[i] = fixed_17
                confidences[i] = max(confidences[i], 0.85)
                top_k_candidates[i] = [(fixed_17, confidences[i])] + [c for c in cands if c[0] != fixed_17]
        
        timing['ocr_ms'] = (time.time() - t_start) * 1000.0
        
        # 4. Hậu xử lý theo luật biển số VN
        t_start = time.time()
        rule_res = correct_plate_string(
            raw_chars,
            layout=layout,
            top_k_candidates=top_k_candidates,
            confidences=confidences,
            line1_count=seg_result.get('line1_count')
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

        tier1_res = {
            'layout': layout,
            'ocr_mode': 'ccl_char',
            'ocr_stage': 'tier1_ccl',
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
            'mutation_count': rule_res.get('mutation_count', 0),
            'quality_info': quality_info,
            'timing': timing
        }

        # =====================================================================
        # HYBRID CASCADE GATE:
        # Chạy Tầng 1 (100% Thuần NumPy CCL + VietPlateCNN) trước.
        # CHỈ kích hoạt Tầng 2 (CCT-S-v1 ONNX) khi Tầng 1 chưa đạt đủ 4 tiêu chí tin cậy:
        #   (1) is_reliable=True, (2) mutation_count <= 1, (3) mean_conf >= 0.85, (4) min_conf >= 0.60
        # =====================================================================
        if self.classifier_type == "hybrid" and self.fast_ocr is not None:
            mean_c1 = float(np.mean(confidences)) if confidences else 0.0
            min_c1 = float(np.min(confidences)) if confidences else 0.0
            tier1_confident = (
                tier1_res['is_reliable']
                and tier1_res['mutation_count'] <= 1
                and 7 <= len(raw_chars) <= 9
                and mean_c1 >= 0.85
                and min_c1 >= 0.60
            )
            if not tier1_confident:
                tier2_res = self._run_fast_ocr_crop(raw_plate_for_tier2, hint_layout, quality_info, t0)
                confs_2 = tier2_res.get('confidences', [])
                mean_c2 = float(np.mean(confs_2)) if confs_2 else 0.0

                use_tier2 = (
                    (tier2_res['is_reliable'] and not tier1_res['is_reliable'])
                    or (tier2_res['is_reliable'] and mean_c2 > mean_c1 + 0.03)
                    or (not tier1_res['is_reliable'] and 7 <= len(tier2_res['raw_chars']) <= 9 and mean_c2 > mean_c1)
                )
                if use_tier2:
                    # Giữ ảnh xử lý Tầng 1 để trực quan hóa đối chứng minh bạch ở Tab 2
                    tier2_res['ocr_mode'] = 'hybrid_tier2'
                    tier2_res['ocr_stage'] = 'tier2_rescue'
                    tier2_res['straight_plate'] = straight_plate
                    tier2_res['binary_plate'] = binary_plate
                    tier2_res['skew_angle'] = skew_angle
                    tier2_res['tier1_summary'] = {
                        'raw_text': tier1_res['raw_text'],
                        'formatted_text': tier1_res['formatted_text'],
                        'mean_conf': mean_c1,
                        'min_conf': min_c1,
                        'is_reliable': tier1_res['is_reliable'],
                    }
                    tier2_res['timing']['deskew_ms'] = timing['deskew_ms']
                    tier2_res['timing']['segmentation_ms'] = timing['segmentation_ms']
                    tier2_res['timing']['ocr_ms'] = timing['ocr_ms'] + tier2_res['timing']['ocr_ms']
                    tier2_res['timing']['total_ms'] = (time.time() - t0) * 1000.0
                    tier2_res['corrections'] = [
                        f"Hybrid Cascade: Tầng 1 Thuần NumPy ('{tier1_res['raw_text']}', TB={mean_c1*100:.1f}%, min={min_c1*100:.1f}%) "
                        f"chưa đạt ngưỡng tin cậy → Tầng 2 (CCT-S-v1) giải cứu (TB={mean_c2*100:.1f}%)."
                    ] + list(tier2_res['corrections'])
                    return tier2_res

        return tier1_res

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
        # - Khi đã nạp YOLOv8n (mAP@0.5 = 99.18%): CHỈ bypass trước YOLO đối với ảnh crop nhỏ sẵn
        #   (h <= 260 và w <= 550, như bộ ảnh mẫu chuẩn data/samples). Ảnh lớn chụp gần xe (có lưới tản nhiệt,
        #   cờ đỏ VIE, cản xe...) PHẢI chạy qua YOLOv8n trước để khoanh khít đúng biển số!
        # - Khi YOLO không tìm thấy biển nào (ảnh cận cảnh đặt trên bàn kích thước lớn), nhánh fallback bên dưới
        #   sẽ tiếp nhận với các ràng buộc nghiêm ngặt.
        is_plate_ar = (2.4 <= ar_img <= 5.5) or (1.05 <= ar_img <= 2.3)
        is_small = (h_img <= 260 and w_img <= 550)
        if is_plate_ar and is_small:
            crop_res = self.process_plate_crop(car_img)
            n_chars = len(crop_res.get('raw_chars', []))
            if 7 <= n_chars <= 9 and crop_res.get('is_reliable', True):
                crop_res['detection_box'] = [0, 0, w_img, h_img]
                crop_res['detection_score'] = 1.0
                crop_res['crop'] = car_img
                crop_res['timing']['detection_ms'] = 0.0
                return [crop_res]

        # 2. Phát hiện biển số trên ảnh xe toàn cảnh bằng YOLOv8 (2 tầng: Tầng 1 >= 0.30, Tầng 2 cứu hộ 0.10..0.30)
        t_detect = time.time()
        detected_plates = self.detector.detect_plates(car_img, include_low_conf=True)
        dt_detect = (time.time() - t_detect) * 1000.0
        
        results = []
        for det in detected_plates:
            box = det['box']
            tier = det.get('tier', 1)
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

            # Áp dụng Cổng chất lượng đầu vào ngay sau Bước 1 để không chạy OCR đoán bừa trên vùng mờ tịt/cắt cụt
            plate_res = self.process_plate_crop(
                crop,
                hint_layout=det.get('type'),
                enforce_quality_gate=True
            )
            plate_res['detection_box'] = box
            plate_res['detection_score'] = det.get('score', 1.0)
            plate_res['detection_tier'] = tier
            plate_res['crop'] = crop
            plate_res['timing']['detection_ms'] = dt_detect
            plate_res['timing']['total_ms'] += dt_detect

            # Nhánh cứu hộ Tầng 2 (0.10 <= score < 0.30, vd: biển vàng ban đêm / biển gắn tem lạ):
            # CHỈ chấp nhận khi vượt qua đầy đủ Cổng chất lượng + Cổng tin cậy OCR nghiêm ngặt (>= 0.72),
            # tuyệt đối không sinh biển ảo trên ảnh nền!
            if tier == 2:
                confs = plate_res.get('confidences', [])
                mean_conf = float(np.mean(confs)) if confs else 0.0
                n_ch = len(plate_res.get('raw_chars', []))
                if not (
                    plate_res.get('is_reliable', False)
                    and 7 <= n_ch <= 9
                    and mean_conf >= 0.72
                    and crop.shape[0] >= 28
                ):
                    continue

            results.append(plate_res)

        # Sắp xếp ưu tiên hiển thị: biển đạt chuẩn tin cậy lên trước, sau đó theo diện tích vùng biển giảm dần
        if len(results) > 1:
            results.sort(
                key=lambda r: (
                    1 if r.get('is_reliable', False) else 0,
                    0 if r.get('confidence_status') == 'LOW_QUALITY_CROP' else 1,
                    r['crop'].shape[0] * r['crop'].shape[1]
                ),
                reverse=True
            )
        
        # Fallback: CHỈ khi YOLOv8n không phát hiện được biển nào
        # - Trường hợp 1 (ảnh crop nhỏ sẵn): h <= 260, w <= 550 hoặc (1.2 <= AR <= 6.5 và h <= 320)
        # - Trường hợp 2 (ảnh chụp cận cảnh biển cỡ lớn mà biển chiếm gần trọn khung hình, VD: ảnh chụp sát biển có cờ VIE):
        #   CHỈ chấp nhận khi thỏa đồng thời 4 điều kiện nghiêm ngặt để tuyệt đối không phát sinh biển ảo trên ảnh nền:
        #   (1) 7 <= số ký tự <= 9, (2) qua cổng tin cậy (is_reliable=True),
        #   (3) độ tin cậy OCR trung bình >= 0.80, (4) chiều cao ký tự đồng đều (CV <= 0.25).
        if len(results) == 0:
            h_img, w_img = car_img.shape[:2]
            ar_img = w_img / float(max(h_img, 1))
            is_small_closeup = (h_img <= 260 and w_img <= 550) or (1.2 <= ar_img <= 6.5 and h_img <= 320)
            is_large_closeup_candidate = (1.05 <= ar_img <= 5.5) and (h_img >= 100 and w_img >= 120)
            if is_small_closeup or is_large_closeup_candidate:
                fallback_res = self.process_plate_crop(car_img)
                n_fb_chars = len(fallback_res.get('raw_chars', []))
                accept_fallback = False
                if is_small_closeup and n_fb_chars > 0:
                    accept_fallback = True
                elif is_large_closeup_candidate and 7 <= n_fb_chars <= 9 and fallback_res.get('is_reliable', False):
                    confs = fallback_res.get('confidences', [])
                    mean_conf = float(np.mean(confs)) if confs else 0.0
                    heights = [b[3] for b in fallback_res.get('char_boxes', [])]
                    cv_h = float(np.std(heights) / max(np.mean(heights), 1e-6)) if heights else 0.0
                    if mean_conf >= 0.80 and cv_h <= 0.25:
                        accept_fallback = True
                if accept_fallback:
                    fallback_res['detection_box'] = [0, 0, w_img, h_img]
                    fallback_res['detection_score'] = 1.0
                    fallback_res['crop'] = car_img
                    fallback_res['timing']['detection_ms'] = dt_detect
                    fallback_res['timing']['total_ms'] += dt_detect
                    results = [fallback_res]
            
        return results
