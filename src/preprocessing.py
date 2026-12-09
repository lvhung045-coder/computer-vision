"""
Module tiền xử lý ảnh hoàn toàn tự cài đặt bằng NumPy (không dùng OpenCV).
Được thiết kế phục vụ đề tài Nhận diện biển số xe Việt Nam (IT3243).
"""

import numpy as np


def rgb_to_gray(img: np.ndarray) -> np.ndarray:
    """
    Chuyển đổi ảnh RGB sang ảnh mức xám (Grayscale).
    Công thức chuẩn quốc tế (ITU-R BT.601-7):
        Y = 0.299 * R + 0.587 * G + 0.114 * B
    
    Args:
        img: np.ndarray shape (H, W, 3) hoặc (H, W), dtype uint8 hoặc float.
    Returns:
        np.ndarray shape (H, W), dtype uint8 [0, 255].
    """
    if img.ndim == 2:
        return img.astype(np.uint8)
    
    # Lấy 3 kênh R, G, B
    r = img[:, :, 0].astype(np.float32)
    g = img[:, :, 1].astype(np.float32)
    b = img[:, :, 2].astype(np.float32)
    
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def create_gaussian_kernel_2d(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Tạo ma trận trọng số Gaussian 2D kích thước (ksize x ksize).
    Công thức: G(x, y) = (1 / (2*pi*sigma^2)) * exp(-(x^2 + y^2) / (2*sigma^2))
    
    Args:
        ksize: Kích thước kernel lẻ (vd: 3, 5, 7).
        sigma: Độ lệch chuẩn (standard deviation).
    Returns:
        np.ndarray shape (ksize, ksize) chuẩn hóa tổng bằng 1.
    """
    if ksize % 2 == 0:
        raise ValueError("Kích thước kernel phải là số lẻ!")
    
    radius = ksize // 2
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    y = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel = kernel / np.sum(kernel)
    return kernel.astype(np.float32)


def convolve2d(img: np.ndarray, kernel: np.ndarray, padding: str = "reflect") -> np.ndarray:
    """
    Tích chập 2D tự cài đặt bằng NumPy với kỹ thuật đệm viền (padding).
    
    Args:
        img: Ảnh xám 2D (H, W).
        kernel: Ma trận lọc 2D (kh, kw), kh và kw là số lẻ.
        padding: 'reflect', 'constant' (0), 'edge'.
    Returns:
        np.ndarray kích thước (H, W) kết quả tích chập.
    """
    kh, kw = kernel.shape
    ph = kh // 2
    pw = kw // 2
    
    h, w = img.shape
    pad_mode = 'reflect' if padding == 'reflect' else ('edge' if padding == 'edge' else 'constant')
    padded = np.pad(img.astype(np.float32), ((ph, ph), (pw, pw)), mode=pad_mode)
    
    # Sử dụng sliding window (hoặc stride tricks / vectorized patch extraction)
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            out += padded[i:i + h, j:j + w] * kernel[i, j]
            
    return out


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Bộ lọc Gaussian làm mịn ảnh, giảm nhiễu hạt trước khi nhị phân hóa.
    
    Args:
        img: Ảnh xám 2D (H, W).
        ksize: Kích thước kernel (mặc định 5).
        sigma: Độ lệch chuẩn Gaussian (mặc định 1.0).
    Returns:
        np.ndarray ảnh đã làm mịn, dtype uint8.
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    kernel = create_gaussian_kernel_2d(ksize, sigma)
    blurred = convolve2d(gray, kernel, padding="reflect")
    return np.clip(np.round(blurred), 0, 255).astype(np.uint8)


def median_blur(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Bộ lọc trung vị (Median Filter) khử nhiễu muối tiêu (salt-and-pepper).
    Đặc biệt hữu ích để loại bỏ các chấm bụi, ốc vít nhỏ trên biển số xe.
    
    Args:
        img: Ảnh xám 2D (H, W).
        ksize: Kích thước cửa sổ lân cận (3, 5,...).
    Returns:
        np.ndarray ảnh sau lọc trung vị, dtype uint8.
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    p = ksize // 2
    h, w = gray.shape
    padded = np.pad(gray, ((p, p), (p, p)), mode='reflect')
    
    # Thu thập các mảng cửa sổ
    windows = []
    for i in range(ksize):
        for j in range(ksize):
            windows.append(padded[i:i + h, j:j + w])
    
    # Xếp chồng và lấy median theo trục 0
    stack = np.stack(windows, axis=0)
    med = np.median(stack, axis=0)
    return med.astype(np.uint8)


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    """
    Cân bằng biểu đồ sắc độ (Histogram Equalization) tự cài bằng NumPy.
    Tăng cường độ tương phản cho các biển số xe chụp trong điều kiện thiếu sáng hoặc lóa nắng.
    
    Công thức:
        1. Tính histogram: h(k) = số pixel có mức xám k (k = 0..255).
        2. Tính xác suất: p(k) = h(k) / (H * W).
        3. Tính hàm phân phối tích lũy: CDF(k) = sum_{j=0}^k p(j).
        4. Ánh xạ mức xám mới: s_k = round((L - 1) * (CDF(k) - CDF_min) / (1 - CDF_min))
    
    Args:
        img: Ảnh xám 2D (H, W).
    Returns:
        np.ndarray ảnh sau cân bằng histogram, dtype uint8.
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    
    # 1. Tính histogram 256 mức
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float32)
    total_pixels = gray.size
    
    # 2. Tính CDF (Cumulative Distribution Function)
    cdf = np.cumsum(hist) / total_pixels
    
    # Tìm giá trị CDF nhỏ nhất khác 0
    nz_indices = np.nonzero(hist)[0]
    if len(nz_indices) == 0:
        return gray.copy()
    cdf_min = cdf[nz_indices[0]]
    
    # 3. Chuẩn hóa và ánh xạ bảng màu LUT (Look-Up Table)
    if 1.0 - cdf_min > 1e-6:
        lut = np.round((cdf - cdf_min) / (1.0 - cdf_min) * 255.0)
    else:
        lut = np.round(cdf * 255.0)
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    
    # 4. Ánh xạ pixel
    return lut[gray]


def clahe(img: np.ndarray, clip_limit: float = 2.0, grid_size: tuple = (3, 6)) -> np.ndarray:
    """
    Cân bằng biểu đồ sắc độ thích nghi giới hạn độ tương phản (CLAHE).
    Hoàn toàn tự cài đặt bằng NumPy thuần (không dùng cv2.createCLAHE).
    
    Nguyên lý:
      1. Chia ảnh xám thành lưới các ô nhỏ (grid_size: gh x gw).
      2. Tính biểu đồ sắc độ (Histogram) trên từng ô.
      3. Cắt tỉa (clip) các bin vượt quá ngưỡng clip_limit và phân phối đều lượng pixel dư thừa
         sang tất cả 256 mức xám nhằm triệt tiêu hiện tượng khuếch đại nhiễu vệt lóa.
      4. Tính CDF và bảng ánh xạ LUT riêng cho từng ô cục bộ.
      5. Áp dụng nội suy song tuyến tính (Bilinear Interpolation) giữa 4 tâm ô lân cận
         để tạo ảnh tăng cường tương phản mịn màng, loại bỏ hoàn toàn đường ranh giới khối.
    
    Args:
        img: Ảnh xám 2D (H, W) hoặc ảnh màu RGB.
        clip_limit: Ngưỡng giới hạn tương phản (thường 2.0 - 3.0).
        grid_size: (số hàng lưới gh, số cột lưới gw), mặc định (3, 6).
    Returns:
        np.ndarray: Ảnh sau cân bằng CLAHE, uint8 [0, 255].
    """
    gray = rgb_to_gray(img) if img.ndim == 3 else img.copy()
    h, w = gray.shape[:2]
    gh, gw = grid_size
    gh = max(1, min(gh, h // 4))
    gw = max(1, min(gw, w // 4))
    
    th = h // gh
    tw = w // gw
    if th == 0 or tw == 0:
        return gray.copy()
        
    # 1. Tính LUT cho từng tile
    luts = np.zeros((gh, gw, 256), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            y1 = r * th
            y2 = (r + 1) * th if r < gh - 1 else h
            x1 = c * tw
            x2 = (c + 1) * tw if c < gw - 1 else w
            
            tile = gray[y1:y2, x1:x2]
            tile_size = tile.size
            if tile_size == 0:
                continue
                
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float32)
            limit = max(1.0, clip_limit * (tile_size / 256.0))
            excess = np.sum(np.maximum(0.0, hist - limit))
            clipped = np.minimum(hist, limit) + (excess / 256.0)
            
            cdf = np.cumsum(clipped)
            cdf = cdf / max(cdf[-1], 1e-6)
            luts[r, c] = np.round(cdf * 255.0)
            
    # 2. Tọa độ tâm các tile
    y_centers = np.array([(r * th + ((r + 1) * th if r < gh - 1 else h) - 1) / 2.0 for r in range(gh)], dtype=np.float32)
    x_centers = np.array([(c * tw + ((c + 1) * tw if c < gw - 1 else w) - 1) / 2.0 for c in range(gw)], dtype=np.float32)
    
    y_idx = np.arange(h, dtype=np.float32)
    x_idx = np.arange(w, dtype=np.float32)
    
    r1 = np.clip(np.searchsorted(y_centers, y_idx) - 1, 0, gh - 1)
    r2 = np.clip(r1 + 1, 0, gh - 1)
    c1 = np.clip(np.searchsorted(x_centers, x_idx) - 1, 0, gw - 1)
    c2 = np.clip(c1 + 1, 0, gw - 1)
    
    denom_y = y_centers[r2] - y_centers[r1]
    denom_y[denom_y == 0] = 1.0
    dy = np.clip((y_idx - y_centers[r1]) / denom_y, 0.0, 1.0)
    
    denom_x = x_centers[c2] - x_centers[c1]
    denom_x[denom_x == 0] = 1.0
    dx = np.clip((x_idx - x_centers[c1]) / denom_x, 0.0, 1.0)
    
    r1_g = r1[:, None]
    r2_g = r2[:, None]
    c1_g = c1[None, :]
    c2_g = c2[None, :]
    dy_g = dy[:, None]
    dx_g = dx[None, :]
    
    val = gray
    f11 = luts[r1_g, c1_g, val]
    f12 = luts[r1_g, c2_g, val]
    f21 = luts[r2_g, c1_g, val]
    f22 = luts[r2_g, c2_g, val]
    
    out = (f11 * (1.0 - dx_g) * (1.0 - dy_g) +
           f12 * dx_g * (1.0 - dy_g) +
           f21 * (1.0 - dx_g) * dy_g +
           f22 * dx_g * dy_g)
           
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def bilinear_resize(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Thu phóng ảnh sử dụng phương pháp nội suy song tuyến tính (Bilinear Interpolation).
    Tự cài đặt hoàn toàn bằng NumPy vectorization.
    
    Cho 4 điểm lân cận Q11(x1, y1), Q12(x1, y2), Q21(x2, y1), Q22(x2, y2):
        f(x, y) ~ f(Q11)(1-dx)(1-dy) + f(Q21)dx(1-dy) + f(Q12)(1-dx)dy + f(Q22)dxdy
    
    Args:
        img: Ảnh 2D (H, W) hoặc 3D (H, W, C).
        target_h: Chiều cao mới mong muốn.
        target_w: Chiều rộng mới mong muốn.
    Returns:
        np.ndarray kích thước (target_h, target_w) hoặc (target_h, target_w, C), dtype uint8.
    """
    src_h, src_w = img.shape[:2]
    
    if src_h == target_h and src_w == target_w:
        return img.copy()
        
    # Tỷ lệ co giãn
    scale_y = src_h / target_h
    scale_x = src_w / target_w
    
    # Tọa độ lưới pixel trên ảnh đích chiếu về ảnh gốc (căn giữa tâm pixel)
    y_dst = np.arange(target_h, dtype=np.float32)
    x_dst = np.arange(target_w, dtype=np.float32)
    
    src_y = (y_dst + 0.5) * scale_y - 0.5
    src_x = (x_dst + 0.5) * scale_x - 0.5
    
    src_y = np.clip(src_y, 0, src_h - 1)
    src_x = np.clip(src_x, 0, src_w - 1)
    
    # 4 góc lân cận
    y1 = np.floor(src_y).astype(np.int32)
    y2 = np.clip(y1 + 1, 0, src_h - 1)
    x1 = np.floor(src_x).astype(np.int32)
    x2 = np.clip(x1 + 1, 0, src_w - 1)
    
    dy = (src_y - y1)[:, np.newaxis] # (target_h, 1)
    dx = (src_x - x1)[np.newaxis, :] # (1, target_w)
    
    # Lưới tọa độ
    y1_grid = y1[:, np.newaxis]
    y2_grid = y2[:, np.newaxis]
    x1_grid = x1[np.newaxis, :]
    x2_grid = x2[np.newaxis, :]
    
    if img.ndim == 2:
        q11 = img[y1_grid, x1_grid].astype(np.float32)
        q12 = img[y2_grid, x1_grid].astype(np.float32)
        q21 = img[y1_grid, x2_grid].astype(np.float32)
        q22 = img[y2_grid, x2_grid].astype(np.float32)
        
        val = (q11 * (1.0 - dx) * (1.0 - dy) +
               q21 * dx * (1.0 - dy) +
               q12 * (1.0 - dx) * dy +
               q22 * dx * dy)
        return np.clip(np.round(val), 0, 255).astype(np.uint8)
    else:
        # Ảnh màu 3 kênh
        c = img.shape[2]
        out = np.zeros((target_h, target_w, c), dtype=np.uint8)
        for ch in range(c):
            q11 = img[y1_grid, x1_grid, ch].astype(np.float32)
            q12 = img[y2_grid, x1_grid, ch].astype(np.float32)
            q21 = img[y1_grid, x2_grid, ch].astype(np.float32)
            q22 = img[y2_grid, x2_grid, ch].astype(np.float32)
            
            val = (q11 * (1.0 - dx) * (1.0 - dy) +
                   q21 * dx * (1.0 - dy) +
                   q12 * (1.0 - dx) * dy +
                   q22 * dx * dy)
            out[:, :, ch] = np.clip(np.round(val), 0, 255).astype(np.uint8)
        return out


def _area_weights(src_len: int, dst_len: int) -> np.ndarray:
    """Tạo ma trận trọng số diện tích 1D cho phép thu nhỏ bảo toàn năng lượng."""
    scale = float(src_len) / float(dst_len)
    W = np.zeros((dst_len, src_len), dtype=np.float32)
    for j in range(dst_len):
        start = j * scale
        end = (j + 1) * scale
        i_start = int(np.floor(start))
        i_end = min(int(np.ceil(end)), src_len)
        for i in range(i_start, i_end):
            overlap = max(0.0, min(float(i + 1), end) - max(float(i), start))
            W[j, i] = overlap / scale
    return W


def area_resize(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Thu phóng ảnh theo phương pháp trung bình diện tích (Area-averaging Resize) thuần NumPy.
    Chống hiện tượng răng cưa và đứt nét mảnh (aliasing) khi downsampling ảnh độ phân giải lớn
    về kích thước nhỏ (như 20px hoặc 28x28).
    """
    src_h, src_w = img.shape[:2]
    if src_h == target_h and src_w == target_w:
        return img.copy()
    if target_h >= src_h or target_w >= src_w:
        return bilinear_resize(img, target_h, target_w)
    
    Wh = _area_weights(src_h, target_h)
    Ww = _area_weights(src_w, target_w)
    
    if img.ndim == 2:
        res = Wh @ img.astype(np.float32) @ Ww.T
        return np.clip(np.round(res), 0, 255).astype(np.uint8)
    else:
        c = img.shape[2]
        out = np.zeros((target_h, target_w, c), dtype=np.uint8)
        for ch in range(c):
            res = Wh @ img[:, :, ch].astype(np.float32) @ Ww.T
            out[:, :, ch] = np.clip(np.round(res), 0, 255).astype(np.uint8)
        return out

