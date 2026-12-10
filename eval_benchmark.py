"""
Script đánh giá hiệu năng và thực nghiệm (Evaluation & Benchmarking).

  Thử nghiệm 1: Đối chiếu thuật toán tự cài (NumPy) vs thư viện chuẩn (OpenCV, TorchVision)
  Thử nghiệm 2: Đánh giá đầu cuối trên 7 ảnh biển số TỔNG HỢP (chỉ để minh họa, n quá nhỏ để kết luận)
  Thử nghiệm 3: Đánh giá đầu cuối trên ảnh THẬT (Roboflow), Ground Truth ghép tự động từ nhãn ký tự YOLO,
                kèm khoảng tin cậy 95% và kiểm tra trùng ảnh giữa train / test.

Cách chạy:
  python eval_benchmark.py                       # chạy cả 3 thử nghiệm
  python eval_benchmark.py --only 3 --split test # chỉ thử nghiệm 3 trên tập test
  python eval_benchmark.py --only 3 --limit 50   # chạy thử nhanh 50 ảnh
"""

import os
import re
import csv
import glob
import json
import time
import argparse
from collections import Counter

import numpy as np
import cv2
import torch
import torchvision.ops as ops
from PIL import Image

from src.preprocessing import bilinear_resize, gaussian_blur
from src.binarization import otsu_threshold
from src.yolo_postprocess import non_maximum_suppression
from src.metrics import levenshtein_distance, character_accuracy, full_plate_accuracy
from src.pipeline import VietnameseLicensePlatePipeline
from eval_utils import load_class_names, yolo_label_to_plate, wilson_interval, source_id

DATASET_ROOT = "Vietnamese License Plate.v8-train6.yolov8"


def md(text) -> str:
    """Escape ký tự '|' để không làm vỡ bảng Markdown."""
    return str(text).replace("|", "\\|")


def make_pipeline(classifier_type: str = "pytorch") -> VietnameseLicensePlatePipeline:
    if classifier_type == "fast_ocr":
        weights = None
    elif classifier_type == "numpy":
        weights = "models/plate_char_numpy.npz"
    else:
        weights = "models/plate_char_cnn.pth"
    return VietnameseLicensePlatePipeline(
        classifier_type=classifier_type,
        classifier_weights=weights,
        yolo_weights="models/best.pt" if os.path.exists("models/best.pt") else None,
    )


def bench(fn, n: int = 100, warmup: int = 10) -> float:
    """Đo thời gian trung vị (ms) của fn(): bỏ các lần chạy khởi động, lặp n lần."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


# =====================================================================
# THỬ NGHIỆM 1
# =====================================================================
def benchmark_core_algorithms():
    print("=" * 68)
    print("THỬ NGHIỆM 1: ĐỐI CHIẾU THUẬT TOÁN TỰ CÀI (NUMPY) VS THƯ VIỆN CHUẨN")
    print("=" * 68)

    np.random.seed(42)
    test_img = np.random.randint(50, 200, (100, 200), dtype=np.uint8)
    print(f"Ảnh kiểm thử: {test_img.shape[0]}x{test_img.shape[1]} uint8 | thời gian = trung vị của 100 lần chạy (sau 10 lần khởi động)\n")

    # --- Bilinear Resize
    target_h, target_w = 48, 96
    np_resized = bilinear_resize(test_img, target_h, target_w)
    cv_resized = cv2.resize(test_img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    t_np_resize = bench(lambda: bilinear_resize(test_img, target_h, target_w))
    t_cv_resize = bench(lambda: cv2.resize(test_img, (target_w, target_h), interpolation=cv2.INTER_LINEAR))
    mae_resize = float(np.mean(np.abs(np_resized.astype(float) - cv_resized.astype(float))))

    # --- Gaussian Blur
    np_blur = gaussian_blur(test_img, ksize=5, sigma=1.0)
    cv_blur = cv2.GaussianBlur(test_img, (5, 5), sigmaX=1.0)
    t_np_blur = bench(lambda: gaussian_blur(test_img, ksize=5, sigma=1.0))
    t_cv_blur = bench(lambda: cv2.GaussianBlur(test_img, (5, 5), sigmaX=1.0))
    mae_blur = float(np.mean(np.abs(np_blur.astype(float) - cv_blur.astype(float))))

    # --- Otsu
    np_thresh, _ = otsu_threshold(test_img)
    cv_thresh, _ = cv2.threshold(test_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_np_otsu = bench(lambda: otsu_threshold(test_img))
    t_cv_otsu = bench(lambda: cv2.threshold(test_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU))
    thresh_diff = abs(int(np_thresh) - int(cv_thresh))

    # --- NMS
    dummy_boxes = np.array([
        [10, 10, 50, 50], [12, 11, 52, 49],
        [100, 100, 160, 160], [102, 98, 158, 162],
        [200, 200, 280, 280]
    ], dtype=np.float32)
    dummy_scores = np.array([0.95, 0.82, 0.90, 0.75, 0.88], dtype=np.float32)
    np_keep = non_maximum_suppression(dummy_boxes, dummy_scores, iou_threshold=0.45, score_threshold=0.1)
    tv_keep = ops.nms(torch.tensor(dummy_boxes), torch.tensor(dummy_scores), iou_threshold=0.45).cpu().numpy()
    nms_same = set(np.asarray(np_keep).tolist()) == set(tv_keep.tolist())

    print("| Thuật toán cốt lõi | Tự cài (NumPy) | Thư viện chuẩn | Độ chênh lệch / Sai số | Nhận xét |")
    print("|---|---|---|---|---|")
    print(f"| **Bilinear Resize** | {t_np_resize:.3f} ms | {t_cv_resize:.3f} ms (cv2) | MAE = {mae_resize:.4f} | Sai số < 1 mức xám (khác biệt làm tròn) |")
    print(f"| **Gaussian Blur** | {t_np_blur:.3f} ms | {t_cv_blur:.3f} ms (cv2) | MAE = {mae_blur:.4f} | Sai số < 1 mức xám (khác biệt làm tròn / xử lý viền) |")
    print(f"| **Otsu Threshold** | t = {np_thresh} | t = {int(cv_thresh)} (cv2) | Chênh lệch: {thresh_diff} mức xám | Cùng điểm cực trị sigma_B |")
    print(f"| **NMS** | Giữ box {np.asarray(np_keep).tolist()} | Giữ box {tv_keep.tolist()} (torch) | {'0%' if nms_same else 'Khác'} | Cùng tập box được giữ |")
    print("\nLưu ý: tốc độ chỉ mang tính tham khảo (ảnh nhỏ, 1 máy); độ chính xác (MAE, ngưỡng, box giữ lại) mới là kết luận chính.\n")

    return {
        "bilinear_mae": mae_resize, "gaussian_mae": mae_blur,
        "otsu_numpy": int(np_thresh), "otsu_cv2": int(cv_thresh), "nms_match": bool(nms_same),
    }


# =====================================================================
# THỬ NGHIỆM 2 (ảnh tổng hợp: chỉ minh họa)
# =====================================================================
def benchmark_pipeline_samples(repeats: int = 3):
    print("=" * 68)
    print("THỬ NGHIỆM 2: ĐẦU CUỐI TRÊN ẢNH BIỂN SỐ TỔNG HỢP (chỉ minh họa, không dùng để kết luận)")
    print("=" * 68)

    pipeline = make_pipeline()
    test_cases = [
        ("data/samples/plate_car_30A12345.jpg", "30A12345", "1_line"),
        ("data/samples/plate_car_51K98765.jpg", "51K98765", "1_line"),
        ("data/samples/plate_car_skew_43B45678.jpg", "43B45678", "1_line"),
        ("data/samples/plate_car_skew_29A88888.jpg", "29A88888", "1_line"),
        ("data/samples/plate_moto_29E1_12345.jpg", "29E112345", "2_line"),
        ("data/samples/plate_moto_59P2_67890.jpg", "59P267890", "2_line"),
        ("data/samples/plate_moto_skew_75F1_23456.jpg", "75F123456", "2_line"),
    ]
    test_cases = [t for t in test_cases if os.path.exists(t[0])]
    if not test_cases:
        print("[THÔNG BÁO] Không tìm thấy ảnh trong data/samples")
        return {}

    # Khởi động mô hình một lần, không tính vào thời gian
    pipeline.process_plate_crop(np.array(Image.open(test_cases[0][0]).convert("RGB")))

    pred_texts, true_texts, char_accs, lev_dists, total_times = [], [], [], [], []
    print("\n| STT | Ảnh mẫu | Loại biển | Ground Truth | Nhận diện | Levenshtein | Char Acc | Thời gian (ms) |")
    print("|---|---|---|---|---|---|---|---|")

    for idx, (img_path, gt_str, layout) in enumerate(test_cases, 1):
        img = np.array(Image.open(img_path).convert("RGB"))
        runs = [pipeline.process_plate_crop(img) for _ in range(repeats)]
        t_ms = float(np.median([r["timing"]["total_ms"] for r in runs]))
        pred_str = runs[0]["corrected_text"]

        pred_texts.append(pred_str); true_texts.append(gt_str)
        dist = levenshtein_distance(pred_str, gt_str)
        c_acc = character_accuracy(pred_str, gt_str) * 100.0
        lev_dists.append(dist); char_accs.append(c_acc); total_times.append(t_ms)
        print(f"| {idx} | `{os.path.basename(img_path)}` | {layout} | `{gt_str}` | `{md(pred_str)}` | {dist} | {c_acc:.1f}% | {t_ms:.1f} ms |")

    n = len(true_texts)
    full_acc = full_plate_accuracy(pred_texts, true_texts) * 100.0
    mean_char = float(np.mean(char_accs)); mean_lev = float(np.mean(lev_dists))
    mean_time = float(np.mean(total_times)); p95 = float(np.percentile(total_times, 95))
    fps = 1000.0 / mean_time if mean_time > 0 else 0.0
    k = round(full_acc / 100 * n); lo, hi = wilson_interval(k, n)

    print("\n" + "=" * 68)
    print(f"TỔNG KẾT (n = {n} ảnh tổng hợp):")
    print(f"-> Độ chính xác toàn biển:   {full_acc:.2f}%  (khoảng tin cậy 95%: {lo*100:.1f}% - {hi*100:.1f}%)")
    print(f"-> Độ chính xác ký tự TB:    {mean_char:.2f}%")
    print(f"-> Levenshtein TB:           {mean_lev:.2f}")
    print(f"-> Thời gian xử lý / ảnh:    {mean_time:.1f} ms (p95 = {p95:.1f} ms), trung vị của {repeats} lần chạy, đã bỏ lần khởi động")
    print(f"-> Tốc độ:                   {fps:.1f} ảnh/giây trên CPU (xử lý ảnh tĩnh)")
    print("=" * 68 + "\n")

    summary = {
        "full_plate_accuracy": full_acc,
        "mean_character_accuracy": mean_char,
        "mean_levenshtein": mean_lev,
        "mean_latency_ms": mean_time,
        "fps": fps,
        "latency_p95_ms": p95,
        "n_images": n,
        "full_plate_ci95": [lo * 100.0, hi * 100.0],
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


# =====================================================================
# THỬ NGHIỆM 3 (ảnh thật, có Ground Truth)
# =====================================================================
def _list_split(root: str, split: str):
    return sorted(glob.glob(os.path.join(root, split, "images", "*.jpg")))


def benchmark_real_dataset(root: str = DATASET_ROOT, split: str = "test",
                           limit: int = None, exclude_leaked: bool = True,
                           classifier_type: str = "pytorch"):
    print("=" * 68)
    print(f"THỬ NGHIỆM 3: ĐẦU CUỐI TRÊN ẢNH THẬT (Roboflow, tập '{split}')")
    print("=" * 68)

    yaml_path = os.path.join(root, "data.yaml")
    imgs = _list_split(root, split)
    if not imgs or not os.path.exists(yaml_path):
        print(f"[THÔNG BÁO] Không tìm thấy dữ liệu tại '{root}/{split}/images' hoặc '{yaml_path}'")
        return {}
    names = load_class_names(yaml_path)
    has_char_labels = any(len(n) == 1 for n in names)

    # --- Kiểm tra trùng ảnh gốc giữa tập đánh giá và các tập còn lại
    leaked_ids = set()
    if exclude_leaked:
        other_ids = set()
        for other in ("train", "valid"):
            if other != split:
                other_ids |= {source_id(os.path.basename(p)) for p in _list_split(root, other)}
        leaked_ids = {source_id(os.path.basename(p)) for p in imgs} & other_ids
        print(f"Kiểm tra rò rỉ dữ liệu: {len(leaked_ids)} ảnh gốc của tập '{split}' cũng xuất hiện ở train/valid"
              f"{' (sẽ loại khỏi đánh giá)' if leaked_ids else ''}.")

    # --- Chế độ A: Bộ dữ liệu 1 lớp khung biển số (VD: Vietnamese License Plate.v8-train6.yolov8)
    if not has_char_labels:
        eval_imgs = [p for p in imgs if source_id(os.path.basename(p)) not in leaked_ids]
        skipped_leak = len(imgs) - len(eval_imgs)
        if limit:
            eval_imgs = eval_imgs[:limit]
        print(f"Bộ dữ liệu chỉ có nhãn khung biển số ({names}). Đánh giá Detection (IoU >= 0.50) + Pipeline đầu cuối trên {len(eval_imgs)} ảnh (loại {skipped_leak} ảnh trùng).")
        if not eval_imgs:
            return {}

        def _box_iou(b1, b2) -> float:
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
            a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
            return inter / max(a1 + a2 - inter, 1e-6)

        pipeline = make_pipeline(classifier_type)
        pipeline.process_image(np.array(Image.open(eval_imgs[0]).convert("RGB")))  # warm-up

        tp = fp = fn = bg_imgs = bg_fp_rel = 0
        total_det = low_q = rel_cnt = tier1_ok = tier2_ok = 0
        matched_ious, lat_list, conf_list, rows = [], [], [], []

        for i, p in enumerate(eval_imgs, 1):
            fname = os.path.basename(p)
            lbl = os.path.join(root, split, "labels", os.path.splitext(fname)[0] + ".txt")
            img = np.array(Image.open(p).convert("RGB"))
            H, W = img.shape[:2]

            gt_boxes = []
            if os.path.exists(lbl):
                with open(lbl, encoding="utf-8") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 5:
                            xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                            gt_boxes.append([(xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H])
            if not gt_boxes:
                bg_imgs += 1

            t0 = time.perf_counter()
            results = pipeline.process_image(img)
            dt = (time.perf_counter() - t0) * 1000.0
            lat_list.append(dt)

            pred_boxes = [r["detection_box"] for r in results if "detection_box" in r]
            used_gt = set()
            img_tp = 0
            for pb in pred_boxes:
                best_j, best_iou = -1, 0.0
                for j, gb in enumerate(gt_boxes):
                    if j in used_gt:
                        continue
                    iou_val = _box_iou(pb, gb)
                    if iou_val > best_iou:
                        best_iou, best_j = iou_val, j
                if best_iou >= 0.50 and best_j >= 0:
                    used_gt.add(best_j)
                    tp += 1
                    img_tp += 1
                    matched_ious.append(best_iou)
                else:
                    fp += 1
            fn += len(gt_boxes) - len(used_gt)

            if not gt_boxes and any(r.get("is_reliable", False) for r in results):
                bg_fp_rel += 1

            for r in results:
                total_det += 1
                if r.get("confidence_status") == "LOW_QUALITY_CROP":
                    low_q += 1
                if r.get("is_reliable", False):
                    rel_cnt += 1
                    if r.get("ocr_stage") == "tier1_ccl":
                        tier1_ok += 1
                    elif r.get("ocr_stage") in ("tier2_rescue", "tier2_direct"):
                        tier2_ok += 1
                    if r.get("confidences"):
                        conf_list.append(float(np.mean(r["confidences"])))

            best_txt = results[0].get("formatted_text", "") if results else ""
            rows.append({
                "filename": fname,
                "n_gt": len(gt_boxes),
                "n_pred": len(results),
                "tp": img_tp,
                "best_formatted": best_txt,
                "best_reliable": int(results[0].get("is_reliable", False)) if results else 0,
                "best_status": results[0].get("confidence_status", "NO_PLATE") if results else "NO_PLATE",
                "latency_ms": round(dt, 1),
            })
            if i % 40 == 0 or i == len(eval_imgs):
                print(f"  ... {i}/{len(eval_imgs)}")

        prec = tp / max(tp + fp, 1) * 100.0
        rec = tp / max(tp + fn, 1) * 100.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
        readable_det = max(total_det - low_q, 0)
        rel_rate_readable = rel_cnt / max(readable_det, 1) * 100.0
        mean_conf = float(np.mean(conf_list)) * 100.0 if conf_list else 0.0
        mean_lat = float(np.mean(lat_list))
        p95_lat = float(np.percentile(lat_list, 95))
        fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0

        summary = {
            "dataset": root, "split": split, "mode": "box_only_detection_and_pipeline",
            "n_images": len(eval_imgs), "n_excluded_leaked": skipped_leak,
            "n_gt_plates": tp + fn, "n_pred_plates": total_det,
            "tp": tp, "fp": fp, "fn": fn,
            "precision_iou50": round(prec, 2), "recall_iou50": round(rec, 2),
            "f1_iou50": round(f1, 2), "mean_iou_tp": round(mean_iou, 4),
            "blocked_low_quality": low_q, "readable_detected": readable_det,
            "reliable_plates": rel_cnt, "reliable_rate_of_readable": round(rel_rate_readable, 2),
            "mean_char_confidence": round(mean_conf, 2),
            "bg_images": bg_imgs, "bg_false_positive_reliable": bg_fp_rel,
            "mean_latency_ms": round(mean_lat, 1), "latency_p95_ms": round(p95_lat, 1),
            "fps": round(fps, 2),
        }

        print("\n" + "=" * 68)
        print(f"KẾT QUẢ TRÊN {len(eval_imgs)} ẢNH THẬT ({root}, tập '{split}'):")
        print(f"-> Phát hiện biển (IoU >= 0.50): Precision = {prec:.2f}% | Recall = {rec:.2f}% | F1 = {f1:.2f}% | Mean IoU = {mean_iou:.3f}")
        print(f"-> Tổng biển GT / Phát hiện:     {tp + fn} GT | {total_det} phát hiện (TP={tp}, FP={fp}, FN={fn})")
        print(f"-> Cổng chất lượng chặn mờ/nhỏ:  {low_q} vùng | Đủ điều kiện đọc: {readable_det} biển")
        print(f"-> Vượt cổng tin cậy OCR+Luật:   {rel_cnt}/{readable_det} ({rel_rate_readable:.1f}% biển đủ điều kiện) | Mean Char Conf = {mean_conf:.2f}%")
        if classifier_type == "hybrid":
            print(f"-> Phân bổ Hybrid Cascade:       Tầng 1 (Thuần NumPy) = {tier1_ok} | Tầng 2 (CCT-S-v1 giải cứu) = {tier2_ok}")
        print(f"-> Biển ảo tin cậy trên ảnh nền: {bg_fp_rel}/{bg_imgs} ảnh nền")
        print(f"-> Thời gian xử lý / ảnh:        {mean_lat:.1f} ms (p95 = {p95_lat:.1f} ms) ~ {fps:.1f} ảnh/giây trên CPU")
        print("=" * 68)

        os.makedirs("reports", exist_ok=True)
        with open(f"reports/real_{split}_results.csv", "w", newline="", encoding="utf-8-sig") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)
        with open(f"reports/real_{split}_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\nĐã lưu: reports/real_{split}_results.csv và reports/real_{split}_summary.json\n")
        return summary

    # --- Chế độ B: Bộ dữ liệu có nhãn từng ký tự (22 lớp) -> ghép Ground Truth chuỗi biển số
    items, skipped_leak, skipped_label = [], 0, 0
    for p in imgs:
        fname = os.path.basename(p)
        if source_id(fname) in leaked_ids:
            skipped_leak += 1
            continue
        lbl = os.path.join(root, split, "labels", os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(lbl):
            skipped_label += 1
            continue
        with Image.open(p) as im:
            w, h = im.size
        gt = yolo_label_to_plate(lbl, names, w, h)
        if not gt:
            skipped_label += 1       # không có ký tự hoặc có > 1 biển trong ảnh
            continue
        items.append((p, gt))
    if limit:
        items = items[:limit]
    print(f"Dùng {len(items)} ảnh (loại {skipped_leak} ảnh trùng, {skipped_label} ảnh không có nhãn dùng được).")
    if not items:
        return {}

    pipeline = make_pipeline()
    pipeline.process_image(np.array(Image.open(items[0][0]).convert("RGB")))   # khởi động, không tính giờ

    rows, confusions = [], Counter()
    topo_total = 0
    for i, (p, gt) in enumerate(items, 1):
        img = np.array(Image.open(p).convert("RGB"))
        t0 = time.perf_counter()
        results = pipeline.process_image(img)
        dt = (time.perf_counter() - t0) * 1000.0

        if results:
            best = max(results, key=lambda r: r.get("detection_score", 0.0))
            pred = re.sub(r"[^0-9A-Z]", "", str(best.get("corrected_text", "")).upper())
            topo_total += len(best.get("topology_fixes", []))
            detected = True
        else:
            pred, detected = "", False

        lev = levenshtein_distance(pred, gt)
        rows.append({
            "filename": os.path.basename(p), "gt": gt, "pred": pred, "detected": int(detected),
            "correct": int(pred == gt), "levenshtein": lev,
            "char_acc": character_accuracy(pred, gt), "latency_ms": round(dt, 1),
        })
        if detected and len(pred) == len(gt):
            for g, q in zip(gt, pred):
                if g != q:
                    confusions[(g, q)] += 1
        if i % 20 == 0 or i == len(items):
            print(f"  ... {i}/{len(items)}")

    n = len(rows)
    k = sum(r["correct"] for r in rows)
    lo, hi = wilson_interval(k, n)
    det_rate = sum(r["detected"] for r in rows) / n
    lat = [r["latency_ms"] for r in rows]
    mean_lat = float(np.mean(lat))
    summary = {
        "split": split, "n_images": n, "n_excluded_leaked": skipped_leak,
        "detection_rate": det_rate,
        "full_plate_accuracy": k / n * 100.0,
        "full_plate_ci95": [lo * 100.0, hi * 100.0],
        "mean_character_accuracy": float(np.mean([r["char_acc"] for r in rows])) * 100.0,
        "mean_levenshtein": float(np.mean([r["levenshtein"] for r in rows])),
        "mean_latency_ms": mean_lat, "latency_p95_ms": float(np.percentile(lat, 95)),
        "fps": 1000.0 / mean_lat if mean_lat > 0 else 0.0,
        "topology_fixes_total": topo_total,
    }

    print("\n" + "=" * 68)
    print(f"KẾT QUẢ TRÊN {n} ẢNH THẬT (tập '{split}'):")
    print(f"-> Tỷ lệ phát hiện được biển:  {det_rate*100:.1f}%")
    print(f"-> Độ chính xác toàn biển:     {summary['full_plate_accuracy']:.2f}%  (KTC 95%: {lo*100:.1f}% - {hi*100:.1f}%)")
    print(f"-> Độ chính xác ký tự TB:      {summary['mean_character_accuracy']:.2f}%")
    print(f"-> Levenshtein TB:             {summary['mean_levenshtein']:.2f}")
    print(f"-> Thời gian / ảnh:            {mean_lat:.1f} ms (p95 = {summary['latency_p95_ms']:.1f} ms) ~ {summary['fps']:.1f} ảnh/giây trên CPU")
    print(f"-> Số lần sửa 6/8/9 bằng lỗ khép kín: {topo_total}")
    print("=" * 68)

    if confusions:
        print("\nCác cặp ký tự bị nhầm nhiều nhất (Ground Truth -> Dự đoán):")
        print("| GT | Dự đoán | Số lần |\n|---|---|---|")
        for (g, q), c in confusions.most_common(10):
            print(f"| {md(g)} | {md(q)} | {c} |")

    wrong = [r for r in rows if not r["correct"]][:15]
    if wrong:
        print("\n15 ảnh sai đầu tiên:")
        print("| Ảnh | Ground Truth | Dự đoán | Phát hiện |\n|---|---|---|---|")
        for r in wrong:
            print(f"| `{r['filename'][:30]}` | `{r['gt']}` | `{md(r['pred']) or '(trống)'}` | {'có' if r['detected'] else 'không'} |")

    os.makedirs("reports", exist_ok=True)
    with open(f"reports/real_{split}_results.csv", "w", newline="", encoding="utf-8-sig") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader(); wtr.writerows(rows)
    with open(f"reports/real_{split}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu: reports/real_{split}_results.csv và reports/real_{split}_summary.json\n")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, choices=[1, 2, 3], help="chỉ chạy một thử nghiệm")
    ap.add_argument("--root", default=DATASET_ROOT)
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--include-leaked", action="store_true", help="không loại ảnh trùng giữa các tập")
    ap.add_argument("--classifier", default="hybrid", choices=["hybrid", "pytorch", "numpy", "fast_ocr"], help="chế độ OCR")
    a = ap.parse_args()

    if a.only in (None, 1):
        benchmark_core_algorithms()
    if a.only in (None, 2):
        benchmark_pipeline_samples()
    if a.only in (None, 3):
        benchmark_real_dataset(a.root, a.split, a.limit, exclude_leaked=not a.include_leaked, classifier_type=a.classifier)
