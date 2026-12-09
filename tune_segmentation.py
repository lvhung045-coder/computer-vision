"""
Script tìm kiếm lưới (Grid Search) để chọn ngưỡng phân đoạn ký tự tối ưu:
  - Chỉ sử dụng tập train và valid để tìm và xác thực tham số
  - Giữ nguyên tập test (47 ảnh) độc lập hoàn toàn cho đánh giá cuối cùng
  - Đo đạc Character Recall, Precision, F1 và Character Count Match
"""

import os
import glob
import json
import time
import numpy as np
from PIL import Image

from src.segmentation import (
    connected_components_labeling,
    detect_plate_layout,
    prepare_binary_plate,
    filter_character_candidates,
    sort_characters
)
from src.yolo_postprocess import compute_iou


def load_dataset_plates(base_dir: str = "vietnam license plate 2.v2i.yolov8", split: str = "valid", max_samples: int = 50):
    img_dir = os.path.join(base_dir, split, "images")
    lbl_dir = os.path.join(base_dir, split, "labels")
    if not os.path.exists(lbl_dir):
        return []
        
    samples = []
    lbl_files = glob.glob(os.path.join(lbl_dir, "*.txt"))
    for lf in lbl_files:
        if len(samples) >= max_samples:
            break
        img_path = lf.replace(".txt", ".jpg").replace("labels", "images")
        if not os.path.exists(img_path):
            continue
            
        with open(lf) as f:
            lines = [l.strip().split() for l in f if l.strip()]
            
        chars = [l for l in lines if int(l[0]) < 20]
        plates = [l for l in lines if int(l[0]) >= 20]
        if not plates or not chars:
            continue
            
        try:
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            pxc, pyc, pbw, pbh = [float(v) for v in plates[0][1:5]]
            px1, py1 = max(0, int((pxc - pbw / 2.0) * w)), max(0, int((pyc - pbh / 2.0) * h))
            px2, py2 = min(w, int((pxc + pbw / 2.0) * w)), min(h, int((pyc + pbh / 2.0) * h))
            
            if px2 - px1 < 20 or py2 - py1 < 10:
                continue
                
            plate_crop = np.array(img)[py1:py2, px1:px2]
            pw, ph = px2 - px1, py2 - py1
            
            gt_boxes = []
            for c in chars:
                cxc, cyc, cbw, cbh = [float(v) for v in c[1:5]]
                cx1 = int((cxc - cbw / 2.0) * w) - px1
                cy1 = int((cyc - cbh / 2.0) * h) - py1
                cx2 = int((cxc + cbw / 2.0) * w) - px1
                cy2 = int((cyc + cbh / 2.0) * h) - py1
                gt_boxes.append([cx1, cy1, cx2 - cx1, cy2 - cy1])
                
            samples.append({
                "file": os.path.basename(img_path),
                "crop": plate_crop,
                "gt_boxes": gt_boxes,
                "hint_layout": "1_line" if int(plates[0][0]) == 20 else "2_line"
            })
        except Exception:
            continue
            
    return samples


def evaluate_segmentation_params(samples, min_h_ratio_2l, max_h_ratio_2l, min_w_h_ratio, min_area_factor):
    total_gt = 0
    total_pred = 0
    true_positives = 0
    exact_count_matches = 0
    
    for s in samples:
        plate = s["crop"]
        gt_boxes = s["gt_boxes"]
        ph, pw = plate.shape[:2]
        total_gt += len(gt_boxes)
        
        bin_img = prepare_binary_plate(plate, hint_layout=s["hint_layout"])
        layout = detect_plate_layout((ph, pw), bin_img, hint=s["hint_layout"])
        labeled, stats = connected_components_labeling(bin_img, connectivity=8)
        
        # Áp dụng tham số lưới tùy biến
        min_h_ratio = 0.15 if layout == "1_line" else min_h_ratio_2l
        max_h_ratio = 0.95 if layout == "1_line" else max_h_ratio_2l
        min_area = max(10, int(min_area_factor * ph * pw))
        
        # Lọc ứng viên theo tham số
        cands = []
        for comp in stats:
            x, y, w, h = comp["bbox"]
            area = comp["area"]
            min_border_w = max(1, int(0.012 * pw))
            if w <= min_border_w and (x <= min_border_w or x + w >= pw - min_border_w):
                continue
            h_ratio = h / float(max(ph, 1))
            w_h_ratio = w / float(max(h, 1))
            if not (min_h_ratio <= h_ratio <= max_h_ratio):
                continue
            tall = (h >= 0.28 * ph)
            m_ratio = min_w_h_ratio if tall else 0.06
            if not (m_ratio <= w_h_ratio <= 1.5):
                continue
            if not (min_area <= area <= int(0.14 * ph * pw)):
                continue
            cands.append(comp)
            
        total_pred += len(cands)
        if len(cands) == len(gt_boxes):
            exact_count_matches += 1
            
        # Tính True Positives theo IoU >= 0.40 với GT boxes
        matched_gt = set()
        for cand in cands:
            cx, cy, cw, ch = cand["bbox"]
            box_pred = np.array([cx, cy, cx + cw, cy + ch], dtype=np.float32)
            best_iou = 0.0
            best_idx = -1
            for g_idx, gbox in enumerate(gt_boxes):
                if g_idx in matched_gt:
                    continue
                gx, gy, gw, gh = gbox
                box_gt = np.array([gx, gy, gx + gw, gy + gh], dtype=np.float32)
                iou = compute_iou(box_pred, box_gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = g_idx
            if best_iou >= 0.40 and best_idx >= 0:
                true_positives += 1
                matched_gt.add(best_idx)
                
    precision = true_positives / float(max(total_pred, 1))
    recall = true_positives / float(max(total_gt, 1))
    f1 = 2 * precision * recall / float(max(precision + recall, 1e-6))
    exact_rate = exact_count_matches / float(max(len(samples), 1))
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_rate": exact_rate,
        "tp": true_positives,
        "pred": total_pred,
        "gt": total_gt
    }


def run_grid_search():
    print("=" * 60)
    print("TÌM KIẾM LƯỚI THAM SỐ PHÂN ĐOẠN TRÊN TẬP TRAIN & VALID")
    print("=" * 60)
    
    t0 = time.time()
    train_samples = load_dataset_plates("vietnam license plate 2.v2i.yolov8", split="train", max_samples=40)
    valid_samples = load_dataset_plates("vietnam license plate 2.v2i.yolov8", split="valid", max_samples=40)
    
    print(f"-> Đã tải {len(train_samples)} mẫu train và {len(valid_samples)} mẫu valid.")
    
    grid = [
        {"min_h_2l": 0.12, "max_h_2l": 0.70, "min_w_h": 0.035, "min_area": 0.0005},
        {"min_h_2l": 0.15, "max_h_2l": 0.70, "min_w_h": 0.035, "min_area": 0.0005},
        {"min_h_2l": 0.12, "max_h_2l": 0.75, "min_w_h": 0.035, "min_area": 0.0005},
        {"min_h_2l": 0.12, "max_h_2l": 0.70, "min_w_h": 0.050, "min_area": 0.0005},
        {"min_h_2l": 0.12, "max_h_2l": 0.70, "min_w_h": 0.035, "min_area": 0.0008},
    ]
    
    results = []
    print("\n--- KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TRAIN ---")
    best_config = None
    best_f1 = -1.0
    
    for idx, cfg in enumerate(grid):
        metrics = evaluate_segmentation_params(
            train_samples,
            min_h_ratio_2l=cfg["min_h_2l"],
            max_h_ratio_2l=cfg["max_h_2l"],
            min_w_h_ratio=cfg["min_w_h"],
            min_area_factor=cfg["min_area"]
        )
        print(f"Config {idx + 1} {cfg}: F1={metrics['f1'] * 100:.2f}% | Recall={metrics['recall'] * 100:.2f}% | Precision={metrics['precision'] * 100:.2f}% | ExactRate={metrics['exact_rate'] * 100:.1f}%")
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_config = cfg
            
    print(f"\n==> Cấu hình tối ưu được chọn: {best_config} (Train F1 = {best_f1 * 100:.2f}%)")
    
    # Đánh giá cấu hình tối ưu trên tập VALID (độc lập)
    print("\n--- KIỂM ĐỊNH TRÊN TẬP VALIDATION (ĐỘC LẬP) ---")
    val_metrics = evaluate_segmentation_params(
        valid_samples,
        min_h_ratio_2l=best_config["min_h_2l"],
        max_h_ratio_2l=best_config["max_h_2l"],
        min_w_h_ratio=best_config["min_w_h"],
        min_area_factor=best_config["min_area"]
    )
    print(f"Valid Recall:    {val_metrics['recall'] * 100:.2f}% ({val_metrics['tp']}/{val_metrics['gt']} ký tự)")
    print(f"Valid Precision: {val_metrics['precision'] * 100:.2f}%")
    print(f"Valid F1-score:  {val_metrics['f1'] * 100:.2f}%")
    print(f"Valid Exact Char Count Match: {val_metrics['exact_rate'] * 100:.1f}%")
    
    os.makedirs("reports", exist_ok=True)
    report = {
        "best_config": best_config,
        "train_f1": best_f1,
        "valid_metrics": val_metrics,
        "execution_time_sec": time.time() - t0
    }
    with open("reports/segmentation_tuning.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n-> Đã lưu kết quả tại: reports/segmentation_tuning.json")


if __name__ == "__main__":
    run_grid_search()
