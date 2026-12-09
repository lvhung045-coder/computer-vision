"""
Module hậu xử lý cho mô hình phát hiện đối tượng (YOLO Post-processing) tự cài bằng NumPy.
Gồm:
  - Hàm tính IoU (Intersection over Union) giữa 2 bounding box
  - Hàm tính ma trận IoU cho danh sách các box
  - Thuật toán triệt tiêu cực đại cục bộ (Non-Maximum Suppression - NMS)
  - Hàm đối chiếu kết quả tự cài với TorchVision để chứng minh tính chính xác khi vấn đáp
"""

from typing import List, Tuple
import numpy as np


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Tính chỉ số IoU (Intersection over Union) giữa hai hộp giới hạn.
    Box định dạng: [x1, y1, x2, y2] với (x1, y1) là góc trên-trái, (x2, y2) là góc dưới-phải.
    
    Công thức:
      IoU = Area(Box1 giao Box2) / Area(Box1 hợp Box2)
      Area(Box1 hop Box2) = Area(Box1) + Area(Box2) - Area(Box1 giao Box2)
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    Returns:
        float trong đoạn [0.0, 1.0]
    """
    # Tọa độ vùng giao nhau
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])
    
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    
    area1 = max(0.0, (box1[2] - box1[0])) * max(0.0, (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0])) * max(0.0, (box2[3] - box2[1]))
    
    union_area = area1 + area2 - inter_area
    if union_area <= 1e-9:
        return 0.0
        
    return float(inter_area / union_area)


def compute_iou_vectorized(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """
    Tính IoU giữa 1 box và danh sách N boxes bằng vectorization trong NumPy.
    
    Args:
        box: shape (4,) [x1, y1, x2, y2]
        boxes: shape (N, 4) [[x1, y1, x2, y2], ...]
    Returns:
        np.ndarray shape (N,) chứa IoU với từng box.
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.float32)
        
    inter_x1 = np.maximum(box[0], boxes[:, 0])
    inter_y1 = np.maximum(box[1], boxes[:, 1])
    inter_x2 = np.minimum(box[2], boxes[:, 2])
    inter_y2 = np.minimum(box[3], boxes[:, 3])
    
    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    
    area_box = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_boxes = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    
    union_area = area_box + area_boxes - inter_area
    union_area = np.maximum(union_area, 1e-9)
    
    return inter_area / union_area


def non_maximum_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45,
    score_threshold: float = 0.25,
    iomin_threshold: float = 1.0
) -> np.ndarray:
    """
    Thuật toán Non-Maximum Suppression (NMS) tự cài đặt hoàn toàn bằng NumPy.
    Loại bỏ các bounding box bị trùng lặp, giữ lại box có độ tin cậy cao nhất.
    
    Thuật toán:
      1. Lọc bỏ các box có score < score_threshold.
      2. Sắp xếp các box còn lại theo thứ tự score giảm dần.
      3. Lấy box có score cao nhất (box_best) vào danh sách giữ lại (keep).
      4. Tính IoU giữa box_best và tất cả các box còn lại trong danh sách.
      5. Loại bỏ tất cả các box có IoU > iou_threshold.
      6. Lặp lại bước 3-5 cho đến khi hết box.
    
    Args:
        boxes: np.ndarray shape (N, 4) định dạng [x1, y1, x2, y2].
        scores: np.ndarray shape (N,) độ tin cậy (confidence score).
        iou_threshold: Ngưỡng IoU để loại bỏ box trùng lặp (vd: 0.45).
        score_threshold: Ngưỡng lọc điểm số tối thiểu.
    Returns:
        np.ndarray: Mảng chứa các chỉ số nguyên (indices) của các box được giữ lại.
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)
        
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    
    # 1. Lọc theo score threshold
    valid_mask = scores >= score_threshold
    if not np.any(valid_mask):
        return np.array([], dtype=np.int64)
        
    valid_indices = np.where(valid_mask)[0]
    boxes = boxes[valid_indices]
    scores = scores[valid_indices]
    
    # 2. Sắp xếp theo score giảm dần
    order = np.argsort(scores)[::-1]
    keep = []
    
    # 3. Vòng lặp NMS
    while order.size > 0:
        best_idx = order[0]
        keep.append(valid_indices[best_idx])
        
        if order.size == 1:
            break
            
        rest_idx = order[1:]
        ious = compute_iou_vectorized(boxes[best_idx], boxes[rest_idx])
        
        # Lọc theo IoU thông thường
        mask = (ious <= iou_threshold)
        
        # Nếu bật ngưỡng tỷ lệ bao phủ lọt lòng (IoMIN / Coverage Suppression):
        if iomin_threshold < 1.0:
            inter_x1 = np.maximum(boxes[best_idx, 0], boxes[rest_idx, 0])
            inter_y1 = np.maximum(boxes[best_idx, 1], boxes[rest_idx, 1])
            inter_x2 = np.minimum(boxes[best_idx, 2], boxes[rest_idx, 2])
            inter_y2 = np.minimum(boxes[best_idx, 3], boxes[rest_idx, 3])
            inter_w = np.maximum(0.0, inter_x2 - inter_x1)
            inter_h = np.maximum(0.0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            
            area_best = max(0.0, boxes[best_idx, 2] - boxes[best_idx, 0]) * max(0.0, boxes[best_idx, 3] - boxes[best_idx, 1])
            area_rest = np.maximum(0.0, boxes[rest_idx, 2] - boxes[rest_idx, 0]) * np.maximum(0.0, boxes[rest_idx, 3] - boxes[rest_idx, 1])
            min_area = np.maximum(np.minimum(area_best, area_rest), 1e-9)
            iomin = inter_area / min_area
            mask = mask & (iomin <= iomin_threshold)
        
        # Giữ lại các box sống sót
        surviving = np.where(mask)[0]
        order = rest_idx[surviving]
        
    return np.array(keep, dtype=np.int64)


def compare_with_torchvision_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.45
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    Hàm đối chiếu kết quả NMS tự cài với hàm torchvision.ops.nms để bảo vệ khi vấn đáp.
    """
    import torch
    import torchvision.ops as ops
    
    our_keep = non_maximum_suppression(boxes, scores, iou_threshold=iou_threshold, score_threshold=0.0)
    
    t_boxes = torch.tensor(boxes, dtype=torch.float32)
    t_scores = torch.tensor(scores, dtype=torch.float32)
    tv_keep = ops.nms(t_boxes, t_scores, iou_threshold).cpu().numpy()
    
    is_match = np.array_equal(our_keep, tv_keep)
    return is_match, our_keep, tv_keep
