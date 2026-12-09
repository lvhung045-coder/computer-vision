"""
Module các phép toán hình thái học (Mathematical Morphology) tự cài đặt bằng NumPy.
Gồm:
  - Dilation (Giãn nở)
  - Erosion (Xói mòn)
  - Opening (Mở: Xói mòn rồi Giãn nở - loại bỏ nhiễu nhỏ)
  - Closing (Đóng: Giãn nở rồi Xói mòn - nối liền nét đứt)
  - Morphological Gradient (Đạo hàm hình thái học - phát hiện biên)
"""

import numpy as np


def create_structuring_element(shape: str = "rect", size: tuple = (3, 3)) -> np.ndarray:
    """
    Tạo phần tử cấu trúc (Structuring Element - SE).
    
    Args:
        shape: 'rect', 'cross', 'ellipse'.
        size: (height, width) số lẻ.
    Returns:
        np.ndarray ma trận boolean hoặc uint8.
    """
    kh, kw = size
    if shape == "rect":
        return np.ones((kh, kw), dtype=np.uint8)
    elif shape == "cross":
        se = np.zeros((kh, kw), dtype=np.uint8)
        se[kh // 2, :] = 1
        se[:, kw // 2] = 1
        return se
    elif shape == "ellipse":
        y, x = np.ogrid[-kh // 2: kh // 2 + 1, -kw // 2: kw // 2 + 1]
        mask = (x * x) / ((kw / 2.0) ** 2) + (y * y) / ((kh / 2.0) ** 2) <= 1.0
        return mask.astype(np.uint8)
    else:
        return np.ones((kh, kw), dtype=np.uint8)


def dilation(bin_img: np.ndarray, se: np.ndarray = None) -> np.ndarray:
    """
    Phép giãn nở (Dilation) hình thái học.
    Với ảnh nhị phân: pixel đích là 255 nếu bất kỳ pixel lân cận tương ứng với SE là 255.
    
    Args:
        bin_img: Ảnh nhị phân uint8 (0 hoặc 255).
        se: Structuring element (mặc định 3x3 rect).
    Returns:
        np.ndarray ảnh sau giãn nở.
    """
    if se is None:
        se = np.ones((3, 3), dtype=np.uint8)
        
    kh, kw = se.shape
    ph, pw = kh // 2, kw // 2
    h, w = bin_img.shape
    
    padded = np.pad(bin_img, ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    
    # Vectorized sliding window
    windows = []
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                windows.append(padded[i:i + h, j:j + w])
                
    if len(windows) == 0:
        return bin_img.copy()
        
    stack = np.stack(windows, axis=0)
    return np.max(stack, axis=0).astype(np.uint8)


def erosion(bin_img: np.ndarray, se: np.ndarray = None) -> np.ndarray:
    """
    Phép xói mòn (Erosion) hình thái học.
    Với ảnh nhị phân: pixel đích là 255 nếu TẤT CẢ các pixel lân cận tương ứng với SE đều là 255.
    
    Args:
        bin_img: Ảnh nhị phân uint8 (0 hoặc 255).
        se: Structuring element (mặc định 3x3 rect).
    Returns:
        np.ndarray ảnh sau xói mòn.
    """
    if se is None:
        se = np.ones((3, 3), dtype=np.uint8)
        
    kh, kw = se.shape
    ph, pw = kh // 2, kw // 2
    h, w = bin_img.shape
    
    padded = np.pad(bin_img, ((ph, ph), (pw, pw)), mode='constant', constant_values=0)
    
    windows = []
    for i in range(kh):
        for j in range(kw):
            if se[i, j]:
                windows.append(padded[i:i + h, j:j + w])
                
    if len(windows) == 0:
        return bin_img.copy()
        
    stack = np.stack(windows, axis=0)
    return np.min(stack, axis=0).astype(np.uint8)


def opening(bin_img: np.ndarray, se: np.ndarray = None) -> np.ndarray:
    """Phép mở (Opening): Xói mòn trước rồi Giãn nở sau."""
    return dilation(erosion(bin_img, se), se)


def closing(bin_img: np.ndarray, se: np.ndarray = None) -> np.ndarray:
    """Phép đóng (Closing): Giãn nở trước rồi Xói mòn sau."""
    return erosion(dilation(bin_img, se), se)


def morphological_gradient(bin_img: np.ndarray, se: np.ndarray = None) -> np.ndarray:
    """Phát hiện đường bao: Dilation - Erosion."""
    return dilation(bin_img, se) - erosion(bin_img, se)
