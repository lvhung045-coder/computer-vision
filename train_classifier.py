"""
Script huấn luyện bộ nhận diện ký tự (Character Classifier Training):
  1. Sinh dữ liệu huấn luyện ký tự 28x28 (0-9, A-Z)
  2. Huấn luyện mô hình PyTorch VietPlateCNN
  3. Huấn luyện mô hình thuần NumPy NumpyCharClassifier
  4. Đánh giá độ chính xác và xuất ma trận nhầm lẫn
  5. Lưu trọng số mô hình vào thư mục models/
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from src.char_classifier import VietPlateCNN, NumpyCharClassifier, CHAR_CLASSES
from synthetic_data import generate_character_dataset, generate_sample_dataset
from src.metrics import confusion_matrix_numpy


def train_models():
    os.makedirs("models", exist_ok=True)
    
    np.random.seed(42)
    torch.manual_seed(42)

    print("=" * 60)
    print("BƯỚC 1: SINH DỮ LIỆU HUẤN LUYỆN KÝ TỰ (28x28 - FONT HẸP & NÉN NGANG)")
    print("=" * 60)
    
    t0 = time.time()
    X_train, y_train, X_test, y_test = generate_character_dataset(
        samples_per_class=240,
        test_per_class=50,
        seed=42
    )
    print(f"-> Tập huấn luyện (Train): {len(X_train)} mẫu ảnh 28x28")
    print(f"-> Tập kiểm thử (Test):     {len(X_test)} mẫu ảnh 28x28 (độc lập)")
    print(f"-> Số lớp ký tự:            {len(CHAR_CLASSES)} (0-9, A-Z)")
    print(f"-> Thời gian sinh dữ liệu:  {time.time() - t0:.2f}s\n")
    
    # -------------------------------------------------------------
    # 2. HUẤN LUYỆN MÔ HÌNH PYTORCH VIETPLATECNN
    # -------------------------------------------------------------
    print("=" * 60)
    print("BƯỚC 2: HUẤN LUYỆN MÔ HÌNH PYTORCH CNN (VietPlateCNN)")
    print("=" * 60)
    
    # Chuẩn bị TensorDataLoader
    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1) / 255.0
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1) / 255.0
    y_test_t = torch.tensor(y_test, dtype=torch.long)
    
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=64, shuffle=False)
    
    # Tải tập validation thật (298 mẫu ký tự thật từ valid split)
    from synthetic_data import load_real_character_dataset
    X_val_real, y_val_real = load_real_character_dataset(splits=['valid'], augment_minority=False)
    has_val_real = len(X_val_real) > 0
    if has_val_real:
        X_val_real_t = torch.tensor(X_val_real, dtype=torch.float32).unsqueeze(1) / 255.0
        y_val_real_t = torch.tensor(y_val_real, dtype=torch.long)
        val_real_loader = DataLoader(TensorDataset(X_val_real_t, y_val_real_t), batch_size=64, shuffle=False)
        print(f"-> Tập đánh giá thực tế (Valid Real): {len(X_val_real)} mẫu ký tự từ valid/")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"-> Thiết bị huấn luyện: {device}")
    
    cnn_model = VietPlateCNN(num_classes=len(CHAR_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.Adam(cnn_model.parameters(), lr=0.001, weight_decay=1e-4)
    num_epochs = 20
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    cnn_start = time.time()
    
    for epoch in range(1, num_epochs + 1):
        cnn_model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            outputs = cnn_model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * xb.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += xb.size(0)
        scheduler.step()
            
        epoch_loss = running_loss / total
        epoch_acc = correct / total * 100.0
        if epoch % 4 == 0 or epoch == num_epochs:
            print(f"  [Epoch {epoch:02d}/{num_epochs:02d}] Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")
            
    # Đánh giá trên tập test tổng hợp
    cnn_model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = cnn_model(xb)
            preds = outputs.argmax(dim=1)
            test_correct += (preds == yb).sum().item()
            test_total += xb.size(0)
            
    cnn_test_acc = test_correct / test_total * 100.0
    print(f"==> KẾT QUẢ PYTORCH CNN TEST ACCURACY: {cnn_test_acc:.2f}%")
    
    # Đánh giá trên tập ký tự THẬT từ valid/
    if has_val_real:
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_real_loader:
                xb, yb = xb.to(device), yb.to(device)
                outputs = cnn_model(xb)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == yb).sum().item()
                val_total += xb.size(0)
        val_real_acc = val_correct / val_total * 100.0
        print(f"==> KẾT QUẢ PYTORCH CNN TRÊN KÝ TỰ THẬT VALIDATION: {val_real_acc:.2f}% ({val_correct}/{val_total})")
    
    cnn_time = time.time() - cnn_start
    print(f"-> Thời gian huấn luyện CNN: {cnn_time:.2f}s")
    
    cnn_weights_path = "models/plate_char_cnn.pth"
    torch.save(cnn_model.state_dict(), cnn_weights_path)
    print(f"-> Đã lưu trọng số PyTorch tại: {cnn_weights_path}\n")
    
    # -------------------------------------------------------------
    # 3. HUẤN LUYỆN MÔ HÌNH THUẦN NUMPY (NumpyCharClassifier)
    # -------------------------------------------------------------
    print("=" * 60)
    print("BƯỚC 3: HUẤN LUYỆN MÔ HÌNH THUẦN NUMPY MLP ")
    print("=" * 60)
    
    numpy_model = NumpyCharClassifier(input_dim=784, hidden1=256, hidden2=128, num_classes=len(CHAR_CLASSES))
    X_train_norm = X_train.astype(np.float32) / 255.0
    X_test_norm = X_test.astype(np.float32) / 255.0
    
    np_start = time.time()
    loss_history = numpy_model.fit(X_train_norm, y_train, epochs=15, batch_size=64, lr=0.001)
    np_time = time.time() - np_start
    
    preds_np, confs_np = numpy_model.predict(X_test_norm)
    np_test_acc = np.mean(preds_np == y_test) * 100.0
    print(f"==> KẾT QUẢ NUMPY MLP TEST ACCURACY: {np_test_acc:.2f}% (Thời gian: {np_time:.2f}s)")
    
    if has_val_real:
        X_val_norm = X_val_real.astype(np.float32) / 255.0
        preds_np_val, _ = numpy_model.predict(X_val_norm)
        np_val_acc = np.mean(preds_np_val == y_val_real) * 100.0
        print(f"==> KẾT QUẢ NUMPY MLP TRÊN KÝ TỰ THẬT VALIDATION: {np_val_acc:.2f}%")
        
    np_weights_path = "models/plate_char_numpy.npz"
    numpy_model.save(np_weights_path)
    print(f"-> Đã lưu trọng số NumPy tại: {np_weights_path}\n")
    
    # -------------------------------------------------------------
    # 4. KIỂM TRA DỮ LIỆU MẪU BIỂN SỐ XE (không ghi đè / tạo thêm file nếu đã có)
    # -------------------------------------------------------------
    if not os.path.exists("data/samples/plate_car_30A12345.jpg"):
        print("=" * 60)
        print("BƯỚC 4: SINH CÁC ẢNH BIỂN SỐ XE MẪU ĐỂ TEST HỆ THỐNG")
        print("=" * 60)
        generate_sample_dataset("data/samples")
    
    print("\n" + "=" * 60)
    print("HOÀN THÀNH QUÁ TRÌNH HUẤN LUYỆN VÀ CHUẨN BỊ MÔ HÌNH!")
    print("=" * 60)


if __name__ == "__main__":
    train_models()
