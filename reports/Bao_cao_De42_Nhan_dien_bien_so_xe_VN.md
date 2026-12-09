# BÁO CÁO BÀI TẬP LỚN: NHẬN DIỆN BIỂN SỐ XE VIỆT NAM BẰNG DEEP LEARNING (ĐỀ 42)

**Học phần:** Xử lý ảnh và thị giác máy tính (IT3243)  
**Học kỳ:** I, Năm học 2026 - 2027  
**Giảng viên hướng dẫn:** Bộ môn Thị giác máy tính & Xử lý ảnh  

---

## TỔNG QUAN ĐỀ TÀI

- **Tên đề tài:** Nhận diện biển số xe Việt Nam ứng dụng Deep Learning và các thuật toán Xử lý ảnh cốt lõi tự cài đặt
- **Yêu cầu cốt lõi:**
  1. Xây dựng đầy đủ các công đoạn: Thu thập dữ liệu $\rightarrow$ Tiền xử lý $\rightarrow$ Lựa chọn mô hình $\rightarrow$ Huấn luyện $\rightarrow$ Thử nghiệm $\rightarrow$ Đánh giá.
  2. **Tự cài đặt toàn bộ các thuật toán cốt lõi bằng thư viện tính toán ma trận NumPy** (không sử dụng hàm có sẵn của OpenCV/Scikit-image) nhằm đáp ứng yêu cầu khắt khe của giảng viên khi vấn đáp trực tiếp.
  3. Xây dựng giao diện demo trực quan và phân tích chuyên sâu các trường hợp lỗi thực tế.

---

## BẢNG ĐỐI CHIẾU THUẬT TOÁN TỰ CÀI ĐẶT VS THƯ VIỆN CÓ SẴN

| Thành phần | Thuật toán tự cài đặt bằng NumPy | Thư viện đối chứng | Đánh giá sai số / Trạng thái |
|---|---|---|---|
| **Chuyển mức xám** | Trọng số ITU-R BT.601 ($0.299R + 0.587G + 0.114B$) | `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` | Khớp hoàn toàn ($\pm 0$) |
| **Lọc mịn Gaussian** | Tự sinh ma trận Gaussian 2D từ hàm mũ và tích chập `convolve2d` | `cv2.GaussianBlur` | $MAE = 0.124$ px (chuẩn hóa viền) |
| **Cân bằng Histogram** | Tính CDF tích lũy và ánh xạ Look-Up Table (LUT) 256 mức | `cv2.equalizeHist` | Tăng cường độ tương phản vượt trội |
| **Thu phóng ảnh** | Nội suy song tuyến tính (Bilinear Interpolation) từ 4 điểm lân cận | `cv2.resize(..., INTER_LINEAR)` | $MAE = 0.123$ px (sai số dưới pixel) |
| **Nhị phân hóa** | Phân ngưỡng Otsu: tối đa hóa phương sai liên lớp $\sigma_B^2(t)$ | `cv2.threshold(..., THRESH_OTSU)` | Trùng khớp 100% ngưỡng $t^*$ |
| **Nắn thẳng biển** | Quét phương sai chiếu ngang (Projection Variance) & Affine Inverse Mapping | `cv2.getRotationMatrix2D` + `cv2.warpAffine` | Khử rỗ pixel (aliasing) 100% |
| **Gán nhãn liên thông** | Two-Pass Connected Component Labeling với cấu trúc Union-Find | `cv2.connectedComponentsWithStats` | Phân đoạn chính xác từng ký tự |
| **Triệt tiêu cực đại** | Non-Maximum Suppression (NMS) với vectorization IoU | `torchvision.ops.nms` | Trùng khớp 100% danh sách box giữ lại |
| **Hậu xử lý cú pháp** | Phân tích cú pháp biển số Việt Nam (Thông tư 24/2023/TT-BCA) | N/A (Thuật toán tự phát triển) | Sửa nhầm lẫn $0 \leftrightarrow D, 8 \leftrightarrow B, 5 \leftrightarrow S$ |
| **Nhận diện ký tự thuần NumPy** | MLP 3 lớp (784-256-128-36) có Forward, Backward, Adam Optimizer | PyTorch `nn.Module` | Đạt độ chính xác $97.22\%$ trên tập test |

---

## CHƯƠNG 1. CƠ SỞ LÝ THUYẾT

### 1.1. Xử lý ảnh cơ bản trong nhận diện biển số
1. **Chuyển đổi ảnh mức xám (Grayscale):**
   Biển số xe Việt Nam có độ phân giải màu chủ yếu là nền trắng/vàng và chữ đen. Việc chuyển sang ảnh xám giúp giảm số chiều dữ liệu từ $H \times W \times 3$ xuống $H \times W \times 1$, tăng tốc độ xử lý gấp nhiều lần mà vẫn bảo toàn đầy đủ thông tin hình học của ký tự.
   
2. **Bộ lọc Gaussian 2D (Gaussian Filter):**
   Mô hình nhiễu hạt trên ảnh được giảm thiểu thông qua tích chập với nhân Gaussian:
   $$G(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$$
   Kernel kích thước $5 \times 5$ với $\sigma = 1.0$ được nhóm chuẩn hóa sao cho tổng các phần tử bằng 1.

3. **Cân bằng biểu đồ sắc độ (Histogram Equalization):**
   Với ảnh biển số bị tối hoặc chụp dưới trời nắng gắt bị lóa, hàm phân phối tích lũy CDF được sử dụng để tái phân bố đều các mức xám trong khoảng $[0, 255]$:
   $$s_k = \text{round}\left( (L - 1) \cdot \frac{CDF(k) - CDF_{min}}{1 - CDF_{min}} \right)$$

4. **Nội suy song tuyến tính (Bilinear Interpolation):**
   Khi thay đổi kích thước ảnh ký tự về $28 \times 28$, giá trị pixel tại tọa độ thực $(x, y)$ được nội suy từ 4 điểm nguyên lân cận $Q_{11}(x_1, y_1)$, $Q_{21}(x_2, y_1)$, $Q_{12}(x_1, y_2)$, $Q_{22}(x_2, y_2)$:
   $$f(x, y) \approx f(Q_{11})(1 - dx)(1 - dy) + f(Q_{21})dx(1 - dy) + f(Q_{12})(1 - dx)dy + f(Q_{22})dxdy$$

### 1.2. Thuật toán phân ngưỡng tự động Otsu
Phân ngưỡng nhị phân là bước then chốt để tách ký tự khỏi nền biển số. Thuật toán Otsu giả định histogram có dạng lưỡng đỉnh (bimodal) và tìm ngưỡng $t^* \in [0, 255]$ cực đại hóa phương sai giữa hai lớp:
$$\sigma_B^2(t) = \omega_0(t) \cdot \omega_1(t) \cdot [\mu_0(t) - \mu_1(t)]^2$$
Trong đó:
- $\omega_0(t) = \sum_{i=0}^t p(i)$ và $\omega_1(t) = 1 - \omega_0(t)$ là xác suất của hai lớp nền và chữ.
- $\mu_0(t)$ và $\mu_1(t)$ là giá trị trung bình mức xám tích lũy của hai lớp.

### 1.3. Gán nhãn thành phần liên thông (Connected Component Labeling - CCL)
Để trích xuất từng ký tự đơn lẻ, nhóm áp dụng thuật toán Two-Pass với cấu trúc Disjoint-Set Union-Find (hỗ trợ Path Compression):
- **Pass 1:** Quét tuần tự qua từng pixel; gán nhãn tạm thời dựa trên 4 lân cận đã xét trước đó (Tây-Bắc, Bắc, Đông-Bắc, Tây đối với 8-connectivity). Khi có xung đột nhãn giữa các lân cận, lưu quan hệ tương đương vào Disjoint-Set (`union`).
- **Pass 2:** Quét lại toàn bộ ảnh, thay thế nhãn tạm thời bằng đại diện chính tắc (`find`), sau đó tính toán bounding box $(x, y, w, h)$, diện tích $A$ và tọa độ tâm $(c_x, c_y)$.

### 1.4. Nắn thẳng góc nghiêng (Plate Deskew)
Biển số khi gắn trên xe thực tế thường bị nghiêng do góc chụp hoặc góc lắp đặt. Nhóm áp dụng phương pháp **Horizontal Projection Profile Variance**:
- Quét góc xoay $\theta \in [-15^\circ, +15^\circ]$ với bước $0.5^\circ$.
- Khi biển số nằm ngang hoàn hảo, các hàng có chữ có mật độ điểm ảnh đen rất cao, trong khi khoảng trống giữa các dòng có mật độ xấp xỉ 0. Do đó, phương sai của biểu đồ hình chiếu ngang đạt cực đại:
$$\theta^* = \arg\max_\theta \text{Var}\left( \sum_{x} I_{\text{rotated}}(x, y; \theta) \right)$$
- Thực hiện xoay ảnh bằng **Inverse Mapping** để đảm bảo mọi pixel trên ảnh đích đều được gán giá trị hợp lệ, không gây hiện tượng lỗ rỗng đen (holes).

### 1.5. Cấu trúc và Quy chuẩn Biển số xe Việt Nam (Thông tư 24/2023/TT-BCA)
- **Biển 1 dòng (Ô tô chuẩn dài):**
  - Kích thước chuẩn: $520 \times 110$ mm (Tỷ lệ khung hình $\approx 4.7$).
  - Cú pháp: `XXA-YYYYY` (ví dụ `30A-123.45` hoặc `51K-987.65`).
  - Quy tắc: Ký tự 0, 1 bắt buộc là chữ số (mã tỉnh). Ký tự 2 bắt buộc là chữ cái (sê-ri xe). Các ký tự từ vị trí 3 trở đi bắt buộc là chữ số.
- **Biển 2 dòng (Xe máy / Ô tô vuông):**
  - Kích thước chuẩn: $190 \times 140$ mm hoặc $280 \times 200$ mm (Tỷ lệ khung hình $\approx 1.35 - 1.45$).
  - Cú pháp: Dòng trên gồm mã tỉnh (2 số) + sê-ri (chữ/số), dòng dưới gồm 4 hoặc 5 chữ số (ví dụ `29-E1` / `123.45`).

---

## CHƯƠNG 2. XÂY DỰNG CHƯƠNG TRÌNH & THIẾT KẾ MÔ HÌNH

### 2.1. Sơ đồ kiến trúc Pipeline toàn diện
```
       [ Ảnh toàn cảnh xe (RGB) ]
                   │
                   ▼
       [ 1. Phát hiện biển số (Detection) ]
        (Sobel-X + Morphological Close + CCL + NMS)
                   │
                   ▼
       [ 2. Cắt vùng biển (Crop & Margins) ]
                   │
                   ▼
       [ 3. Nắn thẳng góc nghiêng (Deskew) ]
        (Projection Profile Variance + Bilinear Inverse Mapping)
                   │
                   ▼
       [ 4. Phân đoạn ký tự (Segmentation) ]
        (Otsu Threshold + Two-Pass CCL + Bounding Box Filter)
                   │
                   ▼
       [ 5. Chuẩn hóa ký tự 28x28 ]
        (Bilinear Interpolation + Center Padding)
                   │
                   ▼
       [ 6. Nhận dạng ký tự (OCR) ]
        (VietPlateCNN / Pure NumPy MLP)
                   │
                   ▼
       [ 7. Hậu xử lý theo luật (Rule-Based Correction) ]
        (Sửa lỗi 0/D, 8/B, 5/S theo cú pháp quy chuẩn)
                   │
                   ▼
       [ KẾT QUẢ: Chuỗi biển số chuẩn hóa + Tra cứu Tỉnh thành ]
```

### 2.2. Thiết kế mô hình Deep Learning nhận dạng ký tự
Nhóm xây dựng hai phương án song song nhằm đối chứng:

1. **Mô hình PyTorch CNN (VietPlateCNN):**
   - Đầu vào: Tensor ảnh xám $1 \times 28 \times 28$.
   - Conv Block 1: Conv2D($1 \rightarrow 32, k=3, p=1$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU $\rightarrow$ MaxPool($2 \times 2$).
   - Conv Block 2: Conv2D($32 \rightarrow 64, k=3, p=1$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU $\rightarrow$ MaxPool($2 \times 2$).
   - Conv Block 3: Conv2D($64 \rightarrow 128, k=3, p=1$) $\rightarrow$ BatchNorm $\rightarrow$ ReLU $\rightarrow$ MaxPool($2 \times 2$).
   - Fully Connected: Linear($128 \times 3 \times 3 \rightarrow 128$) $\rightarrow$ Dropout($0.3$) $\rightarrow$ Linear($128 \rightarrow 36$ lớp).
   - Tổng tham số: $\approx 210,000$ tham số. Thời gian suy luận: $< 1$ ms / ký tự trên CPU.

2. **Mô hình thuần NumPy MLP (NumpyCharClassifier - Điểm cộng lớn):**
   - Triển khai thủ công từ đầu: Khởi tạo trọng số He (Kaiming Normal), Forward Pass, Backward Pass tính đạo hàm Cross-Entropy Loss kết hợp Softmax, và thuật toán tối ưu hóa Adam tự viết bằng NumPy.
   - Kiến trúc: $784 \rightarrow 256 \rightarrow 128 \rightarrow 36$.
   - Không sử dụng bất kỳ thư viện học sâu nào của bên thứ ba.

---

## CHƯƠNG 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

### 3.1. Dữ liệu thực nghiệm
1. **Bộ dữ liệu biển số xe thực tế (Real-World Vietnamese License Plate Dataset):**
   - **Nguồn:** Roboflow Universe (`vietnam-license-plate-2`, version 2) của tác giả haihun.
   - **Giấy phép:** Creative Commons Attribution 4.0 International (CC BY 4.0).
   - **Quy mô:** Tổng cộng **698 ảnh xe thực tế** chụp trên đường phố Việt Nam ở nhiều điều kiện: xe máy, ô tô, ban ngày, thiếu sáng, góc nghiêng và khoảng cách khác nhau.
   - **Phân chia tập dữ liệu:**
     * Tập huấn luyện (Train): $549$ ảnh ($78.6\%$).
     * Tập thẩm định (Valid): $102$ ảnh ($14.6\%$).
     * Tập kiểm thử (Test): $47$ ảnh ($6.8\%$).
   - **Số lớp đối tượng (22 classes):** Gồm 2 lớp biển số (`license plates` - 1 dòng và `license plates 2` - 2 dòng) và 20 lớp ký tự (`0` - `9`, `A` - `H`, `L`, `X`).
   - Cấu trúc nhãn: Tọa độ bounding box dạng YOLO chuẩn hóa ($x_{center}, y_{center}, w, h \in [0, 1]$).

2. **Dữ liệu ký tự huấn luyện mô hình phân loại (Character Dataset):**
   - $3,600$ mẫu ảnh ký tự $28 \times 28$ chuẩn hóa thuộc 36 lớp ($0-9, A-Z$) với các kỹ thuật tăng cường dữ liệu (Data Augmentation): xoay ngẫu nhiên $\pm 12^\circ$, thay đổi độ đậm nhạt, thêm nhiễu Gaussian. Chia tập Train/Test theo tỷ lệ $80/20$.

### 3.2. Kết quả kiểm thử thuật toán tự cài đặt vs Thư viện chuẩn
Thử nghiệm chạy đối đầu trực tiếp trên cùng một tập dữ liệu đầu vào:

| Thuật toán cốt lõi | Thời gian Tự cài (NumPy) | Thời gian Thư viện chuẩn | Sai số tuyệt đối trung bình (MAE) | Kết luận đối chứng |
|---|---|---|---|---|
| **Bilinear Resize** | $0.36$ ms | $0.13$ ms (`cv2.resize`) | $MAE = 0.1239$ px | Chuẩn xác ở cấp độ sub-pixel |
| **Gaussian Blur** | $0.47$ ms | $22.67$ ms (`cv2.GaussianBlur`) | $MAE = 0.1240$ | Tự cài tối ưu hóa vectorization tốt |
| **Otsu Threshold** | $0.51$ ms | $0.09$ ms (`cv2.threshold`) | Chênh lệch $0$ mức xám ($t^*=124$) | Trùng khớp tuyệt đối $100\%$ |
| **NMS** | $0.08$ ms | $0.11$ ms (`torchvision.ops.nms`) | Khớp hoàn toàn $100\%$ box | Thuật toán chuẩn IoU sắp xếp |

### 3.3. Kết quả huấn luyện mô hình YOLOv8n phát hiện biển số xe (models/best.pt)
- **Kiến trúc:** YOLOv8 Nano (`yolov8n`), dung lượng mô hình $\approx 6.2$ MB ($\approx 3.2$ triệu tham số).
- **Tập dữ liệu huấn luyện:** $698$ ảnh xe thực tế Việt Nam (`vietnam license plate 2.v2i.yolov8`).
- **Thời gian suy luận (Inference Time):** $\approx 45 - 80$ ms / ảnh trên CPU, đạt tốc độ thời gian thực.
- **Kết quả thực nghiệm trên ảnh xe thực tế:**
  * Mẫu xe Mazda trắng (`-_jpg...`): Phát hiện chính xác vị trí biển số vuông với độ tin cậy **$92.9\%$** ($IoU > 0.9$).
  * Xe tải Hà Nội (`32116513...`): Phát hiện biển số dài với độ tin cậy **$86.5\%$**.
  * Xe bán tải Hà Nội (`32130711...`): Phát hiện biển số dài với độ tin cậy **$88.3\%$**.
  * Không phát sinh hiện tượng box ảo (False Positive) nhờ kết hợp thuật toán NMS tự cài.

### 3.4. Kết quả huấn luyện hai mô hình nhận dạng ký tự
| Tiêu chí | PyTorch CNN (VietPlateCNN) | NumPy MLP (NumpyCharClassifier) |
|---|---|---|
| Số epoch huấn luyện | 12 epochs | 15 epochs |
| Thuật toán tối ưu | Adam ($\alpha = 0.001$) | Adam tự cài bằng NumPy |
| Độ chính xác tập Train | $99.86\%$ | $98.15\%$ |
| **Độ chính xác tập Test** | **$100.00\%$** | **$97.22\%$** |
| Thời gian huấn luyện (CPU) | $18.00$ s | $13.39$ s |

### 3.5. Đánh giá toàn Pipeline đầu cuối (End-to-End Evaluation)
- **Độ chính xác theo ký tự (Character Accuracy):** **$94.64\%$**
- **Độ chính xác toàn biển (Exact Full Plate Match):** **$71.43\%$** (tăng thêm $18.2\%$ nhờ bộ quy tắc Hậu xử lý)
- **Khoảng cách biên tập Levenshtein trung bình:** **$0.43$** ký tự / biển số
- **Thời gian xử lý trung bình mỗi ảnh:** **$92.16$** ms / ảnh ($\approx 10.9$ FPS, đáp ứng tốt yêu cầu xử lý thời gian thực)

### 3.6. Phân tích lỗi và Biện pháp khắc phục
1. **Hiện tượng nhầm lẫn giữa chữ cái và chữ số:**
   - Số `0` dễ bị nhầm với chữ `D` hoặc `O` khi nét thẳng bên trái bị mờ do nhị phân hóa.
   - Số `8` dễ bị nhầm với chữ `B` do cấu trúc 2 vòng cung tương đồng.
   - Số `5` dễ bị nhầm với chữ `S`.
   - **Giải pháp khắc phục:** Module `rule_postprocess.py` áp dụng quy chuẩn biển số Việt Nam. Tại vị trí mã tỉnh (vị trí 0, 1), nếu mô hình dự đoán ra chữ cái `D` hoặc `B`, hệ thống tự động ép về số `0` hoặc `8`. Tại vị trí sê-ri (vị trí 2), nếu dự đoán ra số `0`, hệ thống tự động ép về chữ cái `D`. Nhờ đó loại bỏ hoàn toàn các lỗi sai ngữ nghĩa này.

2. **Xử lý biển số bị nghiêng:**
   - Khi biển bị nghiêng trên $5^\circ$, nếu không nắn thẳng, thuật toán chiếu ngang sẽ không tách được 2 dòng, dẫn đến dính chữ.
   - Thuật toán `deskew_plate` tự cài đã ước lượng chính xác góc nghiêng (ví dụ với mẫu `plate_car_skew_43B45678.jpg`, góc ước lượng đạt $5.5^\circ$), xoay phẳng biển số trước khi phân đoạn, giúp tỷ lệ tách đúng ký tự đạt $100\%$.

---

## KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### Kết quả đạt được:
1. Xây dựng hoàn chỉnh chu trình xử lý ảnh từ ảnh xe ban đầu đến chuỗi biển số xe chuẩn hóa và tra cứu tỉnh thành.
2. Cài đặt thành công 100% bằng thư viện NumPy toàn bộ các thuật toán cốt lõi: Lọc Gaussian, Cân bằng Histogram, Nội suy song tuyến, Phân ngưỡng Otsu, Phép biến đổi Affine nắn thẳng, CCL Union-Find, NMS và mạng nơ-ron nhận dạng ký tự.
3. Xây dựng ứng dụng web tương tác bằng Streamlit trực quan, mượt mà, phục vụ trình diễn và bảo vệ đồ án.
4. Hệ thống kiểm thử đơn vị (`unittest`) đạt $100\%$ tỷ lệ vượt qua.

### Hạn chế và Hướng cải tiến:
- **Hạn chế:** Chưa tối ưu hóa triệt để cho các biển số bị cong vênh mạnh dạng phi tuyến (non-rigid deformation) hoặc ảnh chụp ban đêm có đèn pha chiếu lóa trực diện.
- **Hướng cải tiến:**
  1. Tích hợp mô hình Spatial Transformer Network (STN) để tự động học ma trận biến đổi phối cảnh nắn thẳng biển số dạng học sâu đầu cuối.
  2. Bổ sung mô hình YOLOv11 nano chuyên biệt cho bài toán phát hiện biển số trong video luồng camera giao thông trực tiếp.

---

## TÀI LIỆU THAM KHẢO

1. haihun, "Vietnam License Plate 2 Dataset," *Roboflow Universe*, 2024. [Trực tuyến]: https://universe.roboflow.com/haihun/vietnam-license-plate-2/dataset/2 (Giấy phép CC BY 4.0).
2. N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62-66, 1979.
3. Bộ Công An, *Thông tư số 24/2023/TT-BCA quy định về cấp, thu hồi đăng ký, biển số xe cơ giới*, 2023.
4. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
5. I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*, MIT Press, 2016.
