"""
Module các độ đo đánh giá mô hình và hệ thống (Evaluation Metrics) tự cài bằng NumPy / Python thuần.
Gồm:
  - Precision, Recall, F1-Score
  - mAP@0.5 (Mean Average Precision tại IoU = 0.5) cho bài toán phát hiện biển số
  - Khoảng cách biên tập Levenshtein (Levenshtein Edit Distance) bằng Quy hoạch động
  - Độ chính xác theo ký tự (Character Accuracy)
  - Độ chính xác toàn biển (Full Plate Accuracy)
  - Ma trận nhầm lẫn (Confusion Matrix)
"""

from typing import List, Dict, Tuple, Any
import numpy as np
from src.yolo_postprocess import compute_iou


def compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    """
    Tính Precision, Recall, F1-Score.
    
    Công thức:
      Precision = TP / (TP + FP)
      Recall = TP / (TP + FN)
      F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    
    return {
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def compute_ap_50(
    pred_boxes: List[np.ndarray],
    pred_scores: List[float],
    gt_boxes: List[np.ndarray],
    iou_thresh: float = 0.5
) -> Dict[str, Any]:
    """
    Tính Average Precision (AP@0.5) cho bài toán phát hiện biển số theo chuẩn Pascal VOC / COCO.
    Sử dụng phương pháp tích phân diện tích dưới đường cong Precision-Recall (All-point interpolation).
    
    Args:
        pred_boxes: Danh sách các box dự đoán [[x1, y1, x2, y2], ...]
        pred_scores: Danh sách điểm tin cậy tương ứng.
        gt_boxes: Danh sách các ground truth boxes.
        iou_thresh: Ngưỡng IoU coi là True Positive (mặc định 0.5).
    Returns:
        dict chứa: 'ap', 'precision', 'recall', 'tp', 'fp', 'fn'
    """
    num_gt = len(gt_boxes)
    num_pred = len(pred_boxes)
    
    if num_gt == 0:
        return {'ap': 0.0, 'precision': 0.0, 'recall': 0.0, 'tp': 0, 'fp': num_pred, 'fn': 0}
        
    if num_pred == 0:
        return {'ap': 0.0, 'precision': 0.0, 'recall': 0.0, 'tp': 0, 'fp': 0, 'fn': num_gt}
        
    # Sắp xếp các dự đoán theo score giảm dần
    sorted_indices = np.argsort(pred_scores)[::-1]
    sorted_boxes = [pred_boxes[i] for i in sorted_indices]
    
    tp_flags = np.zeros(num_pred, dtype=np.float32)
    fp_flags = np.zeros(num_pred, dtype=np.float32)
    gt_matched = np.zeros(num_gt, dtype=bool)
    
    for i, p_box in enumerate(sorted_boxes):
        best_iou = 0.0
        best_gt_idx = -1
        
        for g_idx, g_box in enumerate(gt_boxes):
            iou = compute_iou(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
                
        if best_iou >= iou_thresh and best_gt_idx >= 0:
            if not gt_matched[best_gt_idx]:
                tp_flags[i] = 1.0
                gt_matched[best_gt_idx] = True
            else:
                fp_flags[i] = 1.0 # Bị trùng lặp box (duplicate detection)
        else:
            fp_flags[i] = 1.0
            
    # Tính tích lũy TP và FP
    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)
    
    recalls = cum_tp / float(num_gt)
    precisions = cum_tp / (cum_tp + cum_fp)
    
    # Tính AP bằng All-Point Interpolation (chuẩn COCO / VOC 2010+)
    # Thêm điểm biên (0, 1) và làm mượt đường cong đơn điệu giảm
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])
        
    # Tìm các điểm thay đổi recall
    change_points = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_points + 1] - mrec[change_points]) * mpre[change_points + 1]))
    
    final_tp = int(cum_tp[-1])
    final_fp = int(cum_fp[-1])
    final_fn = num_gt - final_tp
    
    return {
        'ap': ap,
        'precision': float(precisions[-1]) if len(precisions) > 0 else 0.0,
        'recall': float(recalls[-1]) if len(recalls) > 0 else 0.0,
        'tp': final_tp,
        'fp': final_fp,
        'fn': final_fn
    }


def levenshtein_distance(str1: str, str2: str) -> int:
    """
    Tính khoảng cách biên tập Levenshtein giữa 2 chuỗi ký tự bằng Quy hoạch động (Dynamic Programming).
    Số thao tác thêm (insert), xóa (delete), thay thế (replace) tối thiểu để biến chuỗi str1 thành str2.
    
    Toán học:
      D[0, j] = j
      D[i, 0] = i
      D[i, j] = D[i-1, j-1] nếu str1[i] == str2[j]
              = 1 + min(D[i-1, j], D[i, j-1], D[i-1, j-1]) nếu str1[i] != str2[j]
    """
    m, n = len(str1), len(str2)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if str1[i - 1] == str2[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,      # Xóa
                dp[i, j - 1] + 1,      # Thêm
                dp[i - 1, j - 1] + cost # Thay thế
            )
            
    return int(dp[m, n])


def character_accuracy(pred_str: str, true_str: str) -> float:
    """
    Tính độ chính xác ở cấp độ ký tự (Character-level Accuracy) dựa trên khoảng cách Levenshtein.
    Acc = max(0, len(true_str) - dist) / len(true_str)
    """
    if len(true_str) == 0:
        return 1.0 if len(pred_str) == 0 else 0.0
        
    dist = levenshtein_distance(pred_str, true_str)
    acc = max(0.0, float(len(true_str) - dist)) / float(len(true_str))
    return float(acc)


def full_plate_accuracy(pred_list: List[str], true_list: List[str]) -> float:
    """
    Tính độ chính xác toàn biển (Exact Full Plate Accuracy).
    Biển số được tính là ĐÚNG khi và chỉ khi 100% tất cả các ký tự đều khớp chính xác.
    """
    if len(true_list) == 0:
        return 0.0
        
    correct = sum(1 for p, t in zip(pred_list, true_list) if p.strip() == t.strip())
    return float(correct / len(true_list))


def confusion_matrix_numpy(y_true: List[int], y_pred: List[int], num_classes: int) -> np.ndarray:
    """
    Xây dựng ma trận nhầm lẫn (Confusion Matrix) tự cài bằng NumPy.
    Hàng là nhãn thực tế (Ground Truth), cột là nhãn dự đoán (Prediction).
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm
