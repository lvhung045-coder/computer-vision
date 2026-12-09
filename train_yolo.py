"""
Script huấn luyện mô hình YOLOv8 phát hiện biển số xe Việt Nam.
Chạy trên máy tính cá nhân (nếu đã cài ultralytics: pip install ultralytics).
"""

import os
import sys

def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[LỖI] Chưa cài đặt thư viện ultralytics. Hãy chạy lệnh:")
        print("    pip install ultralytics")
        sys.exit(1)
        
    dataset_yaml = os.path.abspath("Vietnamese License Plate.v8-train6.yolov8/data.yaml")
    if not os.path.exists(dataset_yaml):
        print(f"[LỖI] Không tìm thấy file cấu hình: {dataset_yaml}")
        sys.exit(1)
        
    print("=" * 60)
    print("BẮT ĐẦU HUẤN LUYỆN YOLOv8n PHÁT HIỆN BIỂN SỐ XE VIỆT NAM")
    print("=" * 60)
    print(f"File cấu hình: {dataset_yaml}")
    
    # Nạp pretrained model YOLOv8 nano
    model = YOLO("yolov8n.pt")
    
    # Huấn luyện mô hình
    # epochs=30 hoặc 50, imgsz=640
    results = model.train(
        data=dataset_yaml,
        epochs=30,
        imgsz=640,
        batch=8,
        name="yolov8n_bien_so_vn",
        project="runs/detect"
    )
    
    print("\n" + "=" * 60)
    print("HUẤN LUYỆN HOÀN TẤT!")
    print("File trọng số tốt nhất được lưu tại:")
    best_path = "runs/detect/yolov8n_bien_so_vn/weights/best.pt"
    print(f"-> {best_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
