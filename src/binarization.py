"""
Module nhị phân hóa (Binarization) ảnh hoàn toàn tự cài đặt bằng NumPy.
Gồm:
  - Thuật toán phân ngưỡng Otsu (Otsu's Thresholding)
  - Thuật toán phân ngưỡng thích nghi cục bộ (Adaptive Thresholding)
"""

from typing import Tuple
import numpy as np
from src.preprocessing import rgb_to_gray, create_gaussian_kernel_2d, convolve2d


def otsu_threshold(img: np.ndarray, invert: bool = False) -> Tuple[int, np.ndarray]:
    """
    Thuật toán phân ngưỡng tự động Otsu (Nobuyuki Otsu, 1979).
    Tìm ngưỡng t* trong khoảng [0, 255] nhằm tối đa hóa phương sai giữa hai lớp (between-class variance).
    
    Toán học:
      1. Xác suất mức xám: p(i) = n_i / N, với i in [0, 255]
      2. Tỷ lệ tích lũy (trọng số của 2 lớp):
             w0(t) = sum_{i=0}^t p(i)
             w1(t) = sum_{i=t+1}^{255} p(i) = 1 - w0(t)
      3. Trung bình tích lũy:
             mu0(t) = (sum_{i=0}^t i * p(i)) / w0(t)
             mu1(t) = (sum_{i=t+1}^{255} i * p(i)) / w1(t)
      4. Phương sai liên lớp:
             sigma_b^2(t) = w0(t) * w1(t) * [mu0(t) - mu1(t)]^2
      5. Ngưỡng tối ưu:
             t* = argmax_{0 <= t < 255} sigma_b^2(t)
             
    Args:
        img: Ảnh đầu vào 2D hoặc 3D.
        invert: Nếu True, pixel > t sẽ là 0, ngược lại là 255.
    Returns:
        (optimal_threshold, binary_image): Ngưỡng nguyên và ma trận uint8 (0 hoặc 255).
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    if gray.dtype != np.uint8:
        gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    
    # 1. Tính histogram 256 mức
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total_pixels = float(gray.size)
    if total_pixels == 0:
        return 0, np.zeros_like(gray, dtype=np.uint8)
        
    p = hist / total_pixels
    
    # 2. Tính tổng tích lũy w0 và tổng tích lũy có trọng số
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    
    indices = np.arange(256, dtype=np.float64)
    cum_mean = np.cumsum(indices * p)
    total_mean = cum_mean[-1]
    
    # Tránh chia cho 0 tại biên
    valid_mask = (w0 > 1e-9) & (w1 > 1e-9)
    
    # Biểu thức tương đương rút gọn: sigma_b^2 = (total_mean * w0 - cum_mean)^2 / (w0 * (1 - w0))
    numerator = (total_mean * w0 - cum_mean) ** 2
    denominator = w0 * w1
    
    between_class_variance = np.zeros(256, dtype=np.float64)
    between_class_variance[valid_mask] = numerator[valid_mask] / denominator[valid_mask]
    
    # Tìm t có variance lớn nhất
    best_t = int(np.argmax(between_class_variance))
    
    # 3. Tạo ảnh nhị phân
    if invert:
        binary = np.where(gray > best_t, 0, 255).astype(np.uint8)
    else:
        binary = np.where(gray > best_t, 255, 0).astype(np.uint8)
        
    return best_t, binary


def adaptive_threshold(
    img: np.ndarray,
    block_size: int = 15,
    c: float = 8.0,
    method: str = "gaussian",
    invert: bool = False
) -> np.ndarray:
    """
    Thuật toán phân ngưỡng thích nghi cục bộ (Adaptive Thresholding).
    Rất hiệu quả cho biển số xe có bóng râm hoặc ánh sáng không đồng đều.
    
    Ngưỡng tại mỗi pixel (x, y) là giá trị trung bình (hoặc trung bình có trọng số Gaussian)
    của vùng lân cận kích thước block_size trừ đi hằng số C.
    
    Args:
        img: Ảnh đầu vào 2D hoặc 3D.
        block_size: Kích thước vùng lân cận (số lẻ, ví dụ: 11, 15, 21).
        c: Hằng số trừ đi từ giá trị trung bình.
        method: 'mean' (trung bình đều) hoặc 'gaussian' (trung bình trọng số).
        invert: Đảo ngược nhị phân nếu True.
    Returns:
        np.ndarray: Ảnh nhị phân uint8 (0 hoặc 255).
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    if gray.dtype != np.uint8:
        gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    
    if block_size % 2 == 0:
        block_size += 1
        
    if method == "gaussian":
        # Sử dụng kernel Gaussian
        sigma = 0.3 * ((block_size - 1) * 0.5 - 1) + 0.8
        kernel = create_gaussian_kernel_2d(block_size, sigma)
        local_thresh = convolve2d(gray, kernel, padding="reflect") - c
    else:
        # Box mean filter
        kernel = np.ones((block_size, block_size), dtype=np.float32) / (block_size * block_size)
        local_thresh = convolve2d(gray, kernel, padding="reflect") - c
        
    if invert:
        binary = np.where(gray.astype(np.float32) < local_thresh, 255, 0).astype(np.uint8)
    else:
        binary = np.where(gray.astype(np.float32) > local_thresh, 255, 0).astype(np.uint8)
        
    return binary


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Tính tổng cửa sổ (2r+1)x(2r+1) bằng ảnh tích phân (Integral Image) thuần NumPy O(HW)."""
    k = 2 * r + 1
    p = np.pad(a, ((r + 1, r), (r + 1, r)), mode='edge')
    c = p.cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def sauvola_threshold(
    img: np.ndarray,
    win: int = None,
    k: float = 0.2,
    R: float = 128.0,
    invert: bool = False
) -> np.ndarray:
    """
    Phân ngưỡng thích nghi cục bộ Sauvola (Sauvola & Pietikainen, 2000):
      T(x, y) = m(x, y) * [1 + k * (s(x, y) / R - 1)]
    Tự động thích nghi theo trung bình m và độ lệch chuẩn s cục bộ,
    giữ được nét mảnh và vùng tối không đều trên biển số xe.
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    g = gray.astype(np.float64)
    if win is None:
        win = int(g.shape[0] * 0.5)
    win = max(15, int(win)) | 1
    r = win // 2
    n = float((2 * r + 1) ** 2)
    m = _box_sum(g, r) / n
    m2 = _box_sum(g * g, r) / n
    s = np.sqrt(np.maximum(m2 - m * m, 0.0))
    t = m * (1.0 + k * (s / R - 1.0))
    mask = (g < t) if invert else (g > t)
    return np.where(mask, 255, 0).astype(np.uint8)
