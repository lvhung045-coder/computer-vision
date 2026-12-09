"""
Bộ kiểm thử đơn vị (Unit Tests) cho tất cả các thuật toán tự cài bằng NumPy.
Chạy bằng lệnh: python -m unittest tests/test_algorithms.py
"""

import unittest
import numpy as np
import torch

from src.preprocessing import rgb_to_gray, bilinear_resize, gaussian_blur, histogram_equalization
from src.binarization import otsu_threshold, adaptive_threshold
from src.morphology import dilation, erosion, opening, closing
from src.plate_deskew import rotate_image, estimate_skew_angle_moments, find_homography_4pts
from src.segmentation import connected_components_labeling, detect_plate_layout
from src.yolo_postprocess import compute_iou, non_maximum_suppression
from src.metrics import levenshtein_distance, character_accuracy, compute_precision_recall_f1
from src.rule_postprocess import correct_plate_string
from src.char_classifier import NumpyCharClassifier, VietPlateCNN, CHAR_CLASSES


class TestLicensePlateAlgorithms(unittest.TestCase):
    
    def test_rgb_to_gray(self):
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        rgb[:, :] = [255, 0, 0] # Màu đỏ
        gray = rgb_to_gray(rgb)
        self.assertEqual(gray.shape, (10, 10))
        # 0.299 * 255 ~ 76
        self.assertAlmostEqual(gray[0, 0], 76, delta=2)
        
    def test_bilinear_resize(self):
        img = np.arange(16, dtype=np.uint8).reshape((4, 4)) * 15
        resized = bilinear_resize(img, 8, 8)
        self.assertEqual(resized.shape, (8, 8))
        self.assertEqual(resized.dtype, np.uint8)
        
    def test_otsu_threshold(self):
        # Tạo ảnh lưỡng đỉnh rõ ràng: một nửa 40, một nửa 200
        bimodal = np.zeros((50, 50), dtype=np.uint8)
        bimodal[:25, :] = 40
        bimodal[25:, :] = 200
        thresh, binary = otsu_threshold(bimodal)
        # Ngưỡng phải nằm giữa 40 và 200 (thường >= 40 và < 200)
        self.assertTrue(40 <= thresh < 200)
        self.assertEqual(binary[0, 0], 0)
        self.assertEqual(binary[30, 0], 255)
        
    def test_connected_components(self):
        # Tạo ảnh nhị phân với 3 hình chữ nhật tách rời
        bin_img = np.zeros((60, 60), dtype=np.uint8)
        bin_img[5:15, 5:15] = 255   # Comp 1
        bin_img[5:15, 30:40] = 255  # Comp 2
        bin_img[35:45, 20:30] = 255 # Comp 3
        
        _, stats = connected_components_labeling(bin_img, connectivity=8)
        self.assertEqual(len(stats), 3)
        for comp in stats:
            self.assertEqual(comp['area'], 100)
            
    def test_iou_calculation(self):
        box1 = np.array([0, 0, 10, 10], dtype=np.float32) # Diện tích 100
        box2 = np.array([5, 0, 15, 10], dtype=np.float32) # Giao 50, hợp 150
        iou = compute_iou(box1, box2)
        self.assertAlmostEqual(iou, 50.0 / 150.0, places=4)
        
    def test_nms_suppression(self):
        # 2 box trùng lặp cao (IoU ~ 0.85) và 1 box tách rời
        boxes = np.array([
            [10, 10, 50, 50],
            [12, 11, 52, 49],
            [100, 100, 140, 140]
        ], dtype=np.float32)
        scores = np.array([0.95, 0.85, 0.90], dtype=np.float32)
        
        keep = non_maximum_suppression(boxes, scores, iou_threshold=0.45)
        # Phải giữ box 0 và box 2, loại box 1
        self.assertEqual(list(keep), [0, 2])
        
    def test_levenshtein_distance(self):
        d1 = levenshtein_distance("30A12345", "30A12345")
        self.assertEqual(d1, 0)
        d2 = levenshtein_distance("30A12345", "30B12345")
        self.assertEqual(d2, 1)
        d3 = levenshtein_distance("29E1", "29-E1")
        self.assertEqual(d3, 1)
        
    def test_vietnamese_plate_rule_correction(self):
        # Trường hợp ký tự số bị nhầm thành chữ: 3DA12B45 -> Vị trí 1 là D (đổi thành 0), vị trí 5 là B (đổi thành 8)
        raw_chars = ['3', 'D', 'A', '1', '2', 'B', '4', '5']
        res = correct_plate_string(raw_chars, layout='1_line')
        self.assertEqual(res['corrected_text'], "30A12845")
        self.assertEqual(res['formatted_text'], "30A-128.45")
        self.assertEqual(res['province'], "Hà Nội")
        self.assertTrue(len(res['corrections']) >= 2)
        
    def test_numpy_mlp_forward_backward(self):
        mlp = NumpyCharClassifier(input_dim=784, hidden1=64, hidden2=32, num_classes=36)
        dummy_x = np.random.randn(4, 784).astype(np.float32)
        probs = mlp.forward(dummy_x)
        self.assertEqual(probs.shape, (4, 36))
        # Tổng xác suất mỗi hàng xấp xỉ 1
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(4), atol=1e-5)

    def test_clahe_numpy(self):
        from src.preprocessing import clahe
        test_img = np.random.randint(40, 210, (60, 180), dtype=np.uint8)
        out = clahe(test_img, clip_limit=2.0, grid_size=(3, 6))
        self.assertEqual(out.shape, test_img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_sequence_consensus_ngu_quy(self):
        # Biển 29H68668 bị nhầm 2 số 6 thành 8 -> Consensus phục hồi về 29H-666.66
        raw_666 = ['2', '9', 'H', '6', '8', '6', '6', '8']
        res_666 = correct_plate_string(raw_666, layout='1_line')
        self.assertEqual(res_666['formatted_text'], "29H-666.66")
        self.assertEqual(res_666['province'], "Hà Nội")

        # Biển xe máy 36-B8 / 688.88 (chứa số 6 dẫn đầu tứ quý 8) -> Không bị đổi số 6
        raw_36b8 = ['3', '6', 'B', '8', '6', '8', '8', '8', '8']
        res_36b8 = correct_plate_string(raw_36b8, layout='2_line')
        self.assertEqual(res_36b8['formatted_text'], "36-B8 | 688.88")
        self.assertEqual(res_36b8['province'], "Thanh Hóa")

    def test_clear_border_artifacts(self):
        from src.segmentation import clear_border_artifacts
        bin_img = np.zeros((60, 180), dtype=np.uint8)
        # Tạo viền khung dài ở mép trên (y=0..2, toàn bộ width)
        bin_img[:3, :] = 255
        # Tạo ký tự ở giữa (x=40..50, y=20..40)
        bin_img[20:40, 40:50] = 255
        cleaned = clear_border_artifacts(bin_img)
        # Viền mép trên phải bị xóa, ký tự giữa phải được bảo toàn
        self.assertEqual(np.sum(cleaned[:3, :]), 0)
        self.assertTrue(np.sum(cleaned[20:40, 40:50]) > 0)


if __name__ == '__main__':
    unittest.main()
