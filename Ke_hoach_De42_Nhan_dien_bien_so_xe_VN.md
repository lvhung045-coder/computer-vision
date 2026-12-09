# Kế hoạch chi tiết: Nhận diện biển số xe Việt Nam bằng Deep Learning (Đề 42)

**Học phần:** Xử lý ảnh và thị giác máy tính (IT3243), Học kỳ I, 2026 - 2027
**Hình thức:** Bài tập lớn, có vấn đáp

---

## 0. Việc phải làm trước tiên

Đề thi ghi rõ: dùng mô hình AI có sẵn thì phải làm **đủ các công đoạn** (thu thập → tiền xử lý → chọn mô hình → huấn luyện → thử nghiệm → đánh giá), **và** vẫn phải **tự cài ít nhất một thuật toán cốt lõi**. Giảng viên lại dặn không dùng hàm có sẵn như OpenCV. Vì vậy cần nhắn giảng viên trước:

> "Em làm đề 42, nhận diện biển số xe Việt Nam. Em dùng PyTorch/Ultralytics YOLO để huấn luyện mô hình phát hiện, còn tiền xử lý, nắn thẳng biển, tách ký tự, NMS, IoU, các độ đo đánh giá và hậu xử lý em tự cài bằng numpy. Như vậy có được không ạ?"

Chưa có xác nhận thì chưa nên làm hướng này. Nên lưu lại tin nhắn/email xác nhận.

---

## 1. Phạm vi và kiến trúc

**Phạm vi:** ảnh tĩnh (video là phần mở rộng), biển Việt Nam 1 dòng và 2 dòng, ban ngày và điều kiện ánh sáng thường.

```
Ảnh xe → [Tiền xử lý] → [YOLO phát hiện biển] → Crop biển
      → [Nắn thẳng (tự cài)] → [Tách dòng / ký tự]
      → [Nhận dạng ký tự] → [Hậu xử lý theo luật biển số VN] → Chuỗi biển số
```

### Hai phương án nhận dạng ký tự

| Phương án | Mô tả | Nhận xét |
|---|---|---|
| A. YOLO thứ hai phát hiện từng ký tự | Mỗi ký tự là một lớp (0-9, A-Z), sắp xếp theo vị trí để ghép chuỗi | Phổ biến với biển VN, xử lý được cả 2 dòng |
| B. Tách ký tự thủ công + CNN phân loại | Otsu, thành phần liên thông tự cài, CNN nhỏ phân loại ảnh ký tự | Nhiều phần tự cài, dễ chứng minh khi vấn đáp |

**Khuyến nghị:** làm **B làm chính** (đáp ứng yêu cầu "tự cài"), **A làm đối chứng** (so sánh hai cách ở chương Thực nghiệm).

---

## 2. Phần TỰ CÀI (đáp ứng yêu cầu thuật toán cốt lõi)

Ghi rõ trong báo cáo bảng "tự cài / dùng thư viện":

| Thành phần | Tự cài bằng numpy |
|---|---|
| Tiền xử lý | Chuyển xám, lọc trung vị/Gaussian, cân bằng histogram, resize (nội suy song tuyến) |
| Nhị phân hóa | Otsu, adaptive threshold |
| Tách ký tự | Thành phần liên thông (BFS/union-find), lọc theo kích thước và tỷ lệ, tách dòng bằng histogram chiếu ngang |
| Nắn thẳng biển | Ước lượng góc nghiêng, biến đổi phối cảnh/affine tự viết |
| Hậu xử lý YOLO | IoU, NMS tự viết (đối chiếu với kết quả của framework) |
| Đánh giá | Precision/recall, mAP@0.5, accuracy theo biển và theo ký tự, ma trận nhầm lẫn, khoảng cách Levenshtein |
| Hậu xử lý theo luật | Sửa lỗi theo định dạng biển VN (ví dụ 2 ký tự đầu phải là số, ký tự thứ 3 là chữ) |
| Tùy chọn (điểm cộng) | Tự viết CNN nhỏ (conv, ReLU, pooling, softmax, lan truyền ngược) bằng numpy trên ảnh ký tự 28x28 |

**Được dùng thư viện/framework cho:** PyTorch, Ultralytics YOLO (huấn luyện), PIL/matplotlib (đọc ảnh, vẽ biểu đồ).

---

## 3. Kế hoạch theo tuần (khoảng 7 tuần, co giãn theo hạn nộp)

### Tuần 1: Chốt đề và dữ liệu
- [ ] Nhắn giảng viên xác nhận phạm vi và framework.
- [ ] Tạo repo GitHub, cấu trúc: `data/`, `src/`, `notebooks/`, `reports/`.
- [ ] Thu thập ảnh: tự chụp (xe máy, ô tô, nhiều góc, nhiều giờ) và tìm bộ dữ liệu biển số Việt Nam công khai (Roboflow Universe, Kaggle). Kiểm tra giấy phép, ghi nguồn vào phụ lục.
- [ ] Mục tiêu: **500-1000 ảnh** cho phát hiện biển; mọi ảnh biển dùng cho nhận dạng ký tự.

### Tuần 2: Gán nhãn và chuẩn bị dữ liệu
- [ ] Gán nhãn bounding box biển số (LabelImg, Roboflow hoặc CVAT), xuất định dạng YOLO.
- [ ] Gán nhãn chuỗi ký tự cho ảnh biển đã crop (CSV: tên ảnh → chuỗi biển).
- [ ] Chia **train/val/test = 70/20/10**, chia theo xe/địa điểm để tránh rò rỉ dữ liệu.
- [ ] Thống kê dữ liệu (số ảnh, phân bố loại biển, màu biển) cho chương 3.
- [ ] Tự cài tiền xử lý (xám, lọc, cân bằng histogram).

### Tuần 3: Huấn luyện YOLO phát hiện biển
- [ ] Dùng bản nhỏ (YOLOv8n/s hoặc YOLO11n/s), huấn luyện trên Google Colab.
- [ ] So sánh: có/không tăng cường dữ liệu, kích thước ảnh 416 so với 640, số epoch.
- [ ] Tự cài IoU, NMS, tính precision/recall/mAP và đối chiếu với framework.

### Tuần 4: Cắt, nắn thẳng, tách ký tự (phần tự cài chính)
- [ ] Crop biển theo bounding box, tự cài nắn thẳng.
- [ ] Nhị phân hóa Otsu, thành phần liên thông, lọc nhiễu, tách dòng và ký tự.
- [ ] Đánh giá riêng: tỷ lệ tách đúng số ký tự trên tập test.

### Tuần 5: Nhận dạng ký tự
- [ ] Tập ký tự: tách từ biển đã gán nhãn, bổ sung dữ liệu tổng hợp (xoay, nhiễu, làm mờ).
- [ ] Huấn luyện CNN nhỏ (2-3 lớp conv) phân loại 0-9, A-Z (nếu bỏ I, O, Q thì ghi rõ lý do).
- [ ] Làm phương án A (YOLO ký tự) để so sánh.
- [ ] Làm hậu xử lý theo luật biển VN.

### Tuần 6: Tích hợp và đánh giá
- [ ] Ghép pipeline đầu cuối, viết giao diện demo (Tkinter/Gradio/Streamlit).
- [ ] Đánh giá đầu cuối trên tập test: accuracy toàn biển, theo ký tự, thời gian xử lý mỗi ảnh.
- [ ] Phân tích lỗi: ánh sáng yếu, nghiêng, bẩn, ký tự dễ nhầm 0/D, 8/B, 5/S.

### Tuần 7: Viết báo cáo và chuẩn bị vấn đáp
- [ ] Hoàn thiện báo cáo 20-50 trang.
- [ ] Đẩy mã nguồn lên GitHub kèm README, hướng dẫn chạy.
- [ ] Làm phiếu đánh giá công việc có ký tay (nếu làm nhóm).
- [ ] Tập vấn đáp: mỗi người giải thích được toàn bộ pipeline, không chỉ phần mình làm.

---

## 4. Thí nghiệm nên có (cho chương Thực nghiệm)

| Thí nghiệm | So sánh | Chỉ số |
|---|---|---|
| Phát hiện biển | Các kích thước ảnh/bản YOLO; có/không augmentation | Precision, recall, mAP@0.5, FPS |
| Nhị phân hóa | Otsu so với adaptive trước khi tách ký tự | Tỷ lệ tách đúng số ký tự |
| Nhận dạng ký tự | CNN phân loại so với YOLO ký tự | Accuracy theo ký tự và theo biển |
| Hậu xử lý | Có/không có luật định dạng biển | Mức tăng accuracy |
| Điều kiện ảnh | Sáng/tối, nghiêng, xa/gần, 1 dòng/2 dòng | Accuracy theo nhóm |
| Tự cài so với framework | NMS, IoU, mAP tự viết so với bản có sẵn | Độ chênh lệch kết quả |

---

## 5. Ánh xạ sang cấu trúc báo cáo

- **Mở đầu:** giới thiệu môn học, bài toán, thành viên và phân công.
- **Chương 1. Cơ sở lý thuyết:** xử lý ảnh cơ bản (histogram, Otsu, thành phần liên thông, biến đổi hình học), CNN, kiến trúc YOLO, IoU/NMS/mAP, cấu trúc biển số Việt Nam.
- **Chương 2. Xây dựng chương trình:** sơ đồ pipeline, thuật toán tự cài (giả mã), thiết kế mô hình, giao diện.
- **Chương 3. Thực nghiệm:** mô tả dữ liệu (nguồn, số lượng, cách gán nhãn, chia tập), bảng kết quả các thí nghiệm ở mục 4, phân tích lỗi.
- **Kết luận:** nội dung đạt được, hạn chế (biển mờ, ban đêm, video), hướng cải tiến.
- **Phụ lục:** link GitHub, tài liệu tham khảo, nguồn dữ liệu.

---

## 6. Rủi ro và cách giảm

| Rủi ro | Cách giảm |
|---|---|
| Giảng viên không cho dùng framework | Hỏi từ tuần 1; dự phòng là hướng cổ điển (Sobel + hình thái + thành phần liên thông) |
| Ít dữ liệu, mô hình quá khớp | Augmentation (xoay nhẹ, độ sáng, nhiễu), dùng mô hình pretrained rồi fine-tune |
| Biển 2 dòng khó tách | Tách dòng bằng histogram chiếu ngang trước, rồi tách ký tự từng dòng |
| Colab hết GPU/giới hạn thời gian | Lưu checkpoint lên Drive thường xuyên, dùng mô hình nhỏ |
| Dữ liệu công khai vướng bản quyền, riêng tư | Kiểm tra giấy phép, làm mờ hoặc không công bố ảnh có người, ghi nguồn |
| Chỉ có một người hiểu code | Mỗi người tự chạy lại toàn pipeline và trả lời thử câu hỏi vấn đáp |

---

## 7. Chia việc (nhóm 3-4 người)

- **Người 1:** thu thập, gán nhãn, thống kê dữ liệu, đánh giá và phân tích lỗi.
- **Người 2:** huấn luyện YOLO, tự cài IoU/NMS/mAP.
- **Người 3:** crop, nắn thẳng, Otsu, tách dòng và ký tự (tự cài).
- **Người 4:** CNN nhận dạng ký tự, hậu xử lý theo luật, giao diện demo.
- **Cả nhóm:** báo cáo, tích hợp, luyện vấn đáp.

Nếu làm một mình: chỉ biển 1 dòng, bỏ phương án A đối chứng, dùng một bản YOLO nhỏ.

---

## 8. Lưu ý quy định đề thi

- Báo cáo **20-50 trang** (không tính bìa, phụ lục, tài liệu tham khảo).
- Nộp file PDF: `Mã đề thi_MSSV-Tên SV/Tên nhóm_Bài thi`; nếu làm nhóm nộp thêm phiếu đánh giá có ký tay: `Mã đề thi_Tên nhóm_Phiếu đánh giá`.
- Nộp qua Elearning bằng tài khoản nhà trường.
- **Không nộp bài, làm sai đề, hoặc vắng vấn đáp = 0 điểm.**
