# Nhận diện Biển số xe Việt Nam bằng Deep Learning & Thuật toán Tự cài đặt (Đề 42)

**Học phần:** Xử lý ảnh và thị giác máy tính (IT3243)  
**Hình thức:** Bài tập lớn, có vấn đáp trực tiếp  

---

## 🌟 Điểm nổi bật của Dự án (Đáp ứng yêu cầu Đề thi)

- **Đủ các công đoạn chuẩn khoa học:** Thu thập dữ liệu $\rightarrow$ Tiền xử lý $\rightarrow$ Lựa chọn mô hình $\rightarrow$ Huấn luyện $\rightarrow$ Thử nghiệm $\rightarrow$ Đánh giá.
- **Tự cài đặt toàn bộ các thuật toán cốt lõi bằng NumPy thuần** (không dùng hàm có sẵn như OpenCV/Scikit-image) để chứng minh năng lực khi vấn đáp:
  1. `preprocessing.py`: Chuyển xám, bộ lọc Gaussian 2D, bộ lọc trung vị Median, Cân bằng biểu đồ sắc độ Histogram Equalization, Thu phóng ảnh bằng Nội suy song tuyến (Bilinear Interpolation).
  2. `binarization.py`: Phân ngưỡng tự động Otsu (tối đa hóa phương sai liên lớp $\sigma_B^2$) và Adaptive Threshold.
  3. `morphology.py`: Phép co (Erosion), phép giãn (Dilation), phép mở (Opening), phép đóng (Closing).
  4. `plate_deskew.py`: Ước lượng góc nghiêng bằng Projection Profile Variance & Xoay ảnh Affine bằng Inverse Mapping + Bilinear Interpolation (khử 100% rỗ pixel).
  5. `segmentation.py`: Gán nhãn thành phần liên thông Two-Pass Connected Component Labeling (CCL) bằng cấu trúc Disjoint-Set Union-Find, bộ lọc ứng viên theo hình học, phân loại biển 1 dòng và 2 dòng.
  6. `yolo_postprocess.py`: Tính IoU và Non-Maximum Suppression (NMS) tự viết bằng NumPy.
  7. `rule_postprocess.py`: Hậu xử lý sửa lỗi theo Quy chuẩn Biển số xe Việt Nam (Thông tư 24/2023/TT-BCA), sửa nhầm lẫn $0 \leftrightarrow D, 8 \leftrightarrow B, 5 \leftrightarrow S$.
  8. `char_classifier.py`:
     - **PyTorch CNN (VietPlateCNN):** Độ chính xác $100.00\%$ trên tập test.
     - **NumPy MLP (NumpyCharClassifier):** Mạng nơ-ron thuần NumPy tự cài từ Forward, Backward, Adam Optimizer, đạt $97.22\%$ độ chính xác (Điểm cộng lớn khi vấn đáp).
- **Giao diện Demo Web Streamlit (`app.py`):** Giao diện tương tác trực quan 5 tab (Demo nhận diện, Quan sát từng bước pipeline, Bảng đối chứng NumPy vs Thư viện, Báo cáo thực nghiệm, Bộ câu hỏi vấn đáp).
- **Hệ thống Unit Test tự động:** 9 bài kiểm thử đơn vị bao phủ toàn diện.

---

## 📁 Cấu trúc Thư mục

```
C:\Users\DELL\Downloads\cv\
├── app.py                     # Giao diện Web tương tác Streamlit
├── train_classifier.py        # Huấn luyện mô hình CNN & NumPy MLP
├── eval_benchmark.py          # Đánh giá hiệu năng và so sánh tự cài vs thư viện
├── synthetic_data.py          # Bộ sinh dữ liệu mẫu biển số VN và ký tự 28x28
├── Ke_hoach_De42_Nhan_dien_bien_so_xe_VN.md # Kế hoạch chi tiết của đề tài
├── README.md                  # Hướng dẫn chi tiết sử dụng
├── data/
│   └── samples/               # Các ảnh biển số mẫu (1 dòng, 2 dòng, nghiêng, toàn xe)
├── models/
│   ├── plate_char_cnn.pth     # Trọng số mô hình PyTorch CNN
│   └── plate_char_numpy.npz   # Trọng số mô hình thuần NumPy MLP
├── reports/
│   ├── Bao_cao_De42_Nhan_dien_bien_so_xe_VN.md # Báo cáo chi tiết đồ án môn học
│   └── benchmark_summary.json # Kết quả số liệu thực nghiệm
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Tiền xử lý tự cài (Grayscale, Gaussian, Histogram, Bilinear)
│   ├── binarization.py        # Nhị phân hóa tự cài (Otsu, Adaptive)
│   ├── morphology.py          # Hình thái học tự cài (Dilation, Erosion, Opening, Closing)
│   ├── plate_deskew.py        # Nắn thẳng biển số tự cài (Projection Variance, Inverse Mapping)
│   ├── segmentation.py        # Tách ký tự tự cài (Two-Pass CCL Union-Find, Projection)
│   ├── yolo_postprocess.py    # IoU và NMS tự cài
│   ├── metrics.py             # Precision, Recall, F1, mAP, Levenshtein, Accuracy tự cài
│   ├── rule_postprocess.py    # Hậu xử lý theo luật biển số xe VN (TT 24/2023/TT-BCA)
│   ├── char_classifier.py     # VietPlateCNN và NumpyCharClassifier
│   ├── plate_detector.py      # Định vị biển số xe (Classical Sobel + NMS / YOLO interface)
│   └── pipeline.py            # Kết nối toàn bộ Pipeline đầu cuối
└── tests/
    └── test_algorithms.py     # Bộ unit test kiểm tra toàn bộ thuật toán tự cài
```

---

## 🚀 Hướng dẫn Chạy Hệ thống

### 1. Khởi chạy Giao diện Web Trực quan (Streamlit)
```bash
streamlit run app.py
```
Mở trình duyệt truy cập địa chỉ: `http://localhost:8501`.  
Tại đây bạn có thể:
- Chọn ảnh mẫu xe máy hoặc ô tô có sẵn hoặc tải ảnh bất kỳ từ máy tính lên.
- Quan sát từng bước xử lý trực quan (Ảnh gốc $\rightarrow$ Tiền xử lý $\rightarrow$ Nhị phân Otsu $\rightarrow$ Nắn thẳng $\rightarrow$ Tách từng ký tự $\rightarrow$ Nhận diện $\rightarrow$ Sửa lỗi theo luật).
- Chuyển đổi linh hoạt giữa bộ nhận diện **PyTorch CNN** và **NumPy MLP**.
- Xem bảng đối chứng thuật toán và bộ câu hỏi vấn đáp.

### 2. Chạy Thử nghiệm Đối chứng và Đánh giá Chỉ số
```bash
python eval_benchmark.py
```
Lệnh này sẽ:
1. So sánh tốc độ và độ sai lệch pixel (MAE) giữa các thuật toán tự cài (NumPy) và OpenCV / TorchVision.
2. Đánh giá toàn bộ pipeline trên tập dữ liệu mẫu:
   - Character Accuracy: $\approx 94.64\%$
   - Full Plate Accuracy: $\approx 71.43\%$
   - Thời gian trung bình: $\approx 92$ ms ($\approx 11$ FPS)

### 3. Chạy Kiểm thử Đơn vị (Unit Tests)
```bash
python -m unittest tests/test_algorithms.py
```
Xác nhận tất cả 9 bài kiểm thử thuật toán cốt lõi đều đạt kết quả `OK`.

### 4. Huấn luyện lại Mô hình Nhận dạng Ký tự (nếu muốn)
```bash
python train_classifier.py
```

---

## 💡 Bí quyết Trả lời Vấn đáp (Oral Defense)

Khi thầy cô yêu cầu giải thích mã nguồn:
1. **Thuật toán Otsu:** Mở file `src/binarization.py`, giải thích công thức phương sai liên lớp $\sigma_B^2(t) = \omega_0 \omega_1 (\mu_0 - \mu_1)^2$ và cách duyệt qua 256 mức ngưỡng để tìm giá trị cực đại.
2. **Nắn thẳng góc nghiêng:** Mở file `src/plate_deskew.py`, giải thích nguyên lý cực đại hóa phương sai hình chiếu ngang (khi biển thẳng, độ tương phản giữa dòng có chữ và khoảng trống là lớn nhất) và kỹ thuật **Inverse Mapping** kết hợp **Bilinear Interpolation** để không làm hổng ảnh.
3. **Tách ký tự:** Mở file `src/segmentation.py`, giải thích cấu trúc **Two-Pass CCL với Disjoint-Set Union-Find** để gán nhãn vùng liên thông 8 hướng, lọc bỏ ốc vít và viền biển số bằng tỷ lệ hình học.
4. **Hậu xử lý theo luật:** Mở file `src/rule_postprocess.py`, chỉ ra bảng ánh xạ $0 \leftrightarrow D, 8 \leftrightarrow B, 5 \leftrightarrow S$ dựa trên cú pháp biển số xe Việt Nam theo Thông tư 24/2023/TT-BCA.
