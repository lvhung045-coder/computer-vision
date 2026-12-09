"""
Module nắn thẳng biển số (Deskew & Geometric Transformation) tự cài bằng NumPy.
Gồm:
  - Ước lượng góc nghiêng bằng phương pháp Phương sai Phóng xạ Chiếu ngang (Projection Profile Variance)
  - Ước lượng góc nghiêng bằng Moment Quán tính (Image Moments)
  - Phép quay Affine tự cài đặt với Inverse Mapping và Nội suy Song tuyến
  - Phép biến đổi Phối cảnh (Perspective Transform) 4 điểm tự cài đặt (DLT + Bilinear Warping)
"""

from typing import Tuple
import numpy as np
from src.preprocessing import rgb_to_gray


def estimate_skew_angle_projection(
    bin_img: np.ndarray,
    angle_range: Tuple[float, float] = (-28.0, 28.0),
    step: float = 0.5
) -> float:
    """
    Ước lượng góc nghiêng của biển số xe bằng phương pháp Cực đại Phương sai Phóng xạ Chiếu ngang.
    (Horizontal Projection Profile Variance Maximization).
    
    Nguyên lý:
      Khi biển số nằm ngang thẳng đứng, các dòng chữ và khoảng trống phân định rõ rệt nhất.
      Do đó, biểu đồ chiếu ngang (tổng số pixel foreground trên mỗi hàng) sẽ có độ nhấp nhô
      (phương sai) lớn nhất tại góc quay đúng.
    
    Args:
        bin_img: Ảnh nhị phân (foreground ký tự là 255, background là 0).
        angle_range: Khoảng góc quét (độ), ví dụ (-20, 20).
        step: Bước nhảy góc quét (độ).
    Returns:
        float: Góc nghiêng ước lượng (độ) cần quay ngược lại để nắn thẳng.
    """
    h_orig, w_orig = bin_img.shape
    ar = w_orig / float(max(h_orig, 1))
    
    # Để tăng tốc độ quét mà không méo tỷ lệ, ta downsample nếu ảnh quá lớn
    sample_img = bin_img
    if h_orig > 100 or w_orig > 250:
        sample_img = bin_img[::2, ::2]
        
    h, w = sample_img.shape
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    
    # Tính mốc phương sai ở góc 0 độ trên CHÍNH sample_img
    proj_0 = np.sum(sample_img, axis=1)
    var_zero = float(np.var(proj_0))
    best_variance = var_zero
    best_rot = 0.0
    
    y_coords, x_coords = np.indices((h, w), dtype=np.float32)
    x_shift = x_coords - cx
    y_shift = y_coords - cy
    
    # GIAI ĐOẠN 1: Quét thô (Coarse Search) từ -20 đến +20 với bước 1.0 độ
    coarse_angles = np.arange(angle_range[0], angle_range[1] + 1.0, 1.0)
    for rot_a in coarse_angles:
        if abs(rot_a) < 1e-4:
            continue
        rad = np.radians(rot_a)
        src_x = np.round(np.cos(rad) * x_shift + np.sin(rad) * y_shift + cx).astype(np.int32)
        src_y = np.round(-np.sin(rad) * x_shift + np.cos(rad) * y_shift + cy).astype(np.int32)
        
        valid = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
        rotated = np.zeros((h, w), dtype=np.uint8)
        rotated[valid] = sample_img[src_y[valid], src_x[valid]]
        
        variance = float(np.var(np.sum(rotated, axis=1)))
        if variance > best_variance:
            best_variance = variance
            best_rot = rot_a
            
    # GIAI ĐOẠN 2: Quét tinh (Fine Search) quanh đỉnh tốt nhất với bước 0.25 độ
    fine_center = best_rot
    fine_angles = np.arange(fine_center - 1.25, fine_center + 1.35, 0.25)
    for rot_a in fine_angles:
        if abs(rot_a) < 1e-4:
            continue
        rad = np.radians(rot_a)
        src_x = np.round(np.cos(rad) * x_shift + np.sin(rad) * y_shift + cx).astype(np.int32)
        src_y = np.round(-np.sin(rad) * x_shift + np.cos(rad) * y_shift + cy).astype(np.int32)
        
        valid = (src_x >= 0) & (src_x < w) & (src_y >= 0) & (src_y < h)
        rotated = np.zeros((h, w), dtype=np.uint8)
        rotated[valid] = sample_img[src_y[valid], src_x[valid]]
        
        variance = float(np.var(np.sum(rotated, axis=1)))
        if variance > best_variance:
            best_variance = variance
            best_rot = rot_a
            
    # Tiêu chuẩn chống xoay sai (Anti-False Rotation Thresholding):
    # Giới hạn góc tối đa theo tỷ lệ khung hình (AR) — biển càng rộng càng ít nghiêng
    if ar >= 2.5:
        max_allowed_angle = 5.0   # biển 1 dòng rất rộng: giới hạn ±5°
    elif ar >= 1.85:
        max_allowed_angle = 8.0   # biển 1 dòng thông thường: giới hạn ±8°
    else:
        max_allowed_angle = 26.0  # biển 2 dòng: cho phép ±26° (hỗ trợ góc chụp 3/4 thực tế)

    # Yêu cầu cải thiện phương sai đủ lớn (tăng ngưỡng để tránh góc giả)
    min_ratio = 1.30 if ar < 1.85 else 1.20
    if (best_variance / max(var_zero, 1.0) < min_ratio) or abs(best_rot) < 1.0 or abs(best_rot) > max_allowed_angle:
        best_rot = 0.0

    return float(best_rot)


def estimate_skew_angle_moments(bin_img: np.ndarray) -> float:
    """
    Ước lượng góc nghiêng bằng Moment quán tính trung tâm bậc 2.
    Góc chính: theta = 0.5 * arctan( 2 * mu11 / (mu20 - mu02) )
    
    Args:
        bin_img: Ảnh nhị phân.
    Returns:
        float: Góc nghiêng (độ).
    """
    y_coords, x_coords = np.where(bin_img > 0)
    if len(x_coords) < 10:
        return 0.0
        
    x_mean = np.mean(x_coords)
    y_mean = np.mean(y_coords)
    
    x_c = x_coords - x_mean
    y_c = y_coords - y_mean
    
    mu20 = np.mean(x_c ** 2)
    mu02 = np.mean(y_c ** 2)
    mu11 = np.mean(x_c * y_c)
    
    if abs(mu20 - mu02) < 1e-6:
        return 0.0
        
    theta_rad = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)
    theta_deg = np.degrees(theta_rad)
    return float(theta_deg)


def rotate_image(
    img: np.ndarray,
    angle_deg: float,
    fill_val: int = 255
) -> np.ndarray:
    """
    Quay ảnh quanh tâm bằng phương pháp Inverse Mapping và Nội suy Song tuyến (Bilinear Interpolation).
    Không dùng hàm cv2.warpAffine / cv2.getRotationMatrix2D.
    
    Ngăn ngừa hiện tượng rỗ pixel (aliasing/holes) khi xoay bằng forward mapping.
    
    Args:
        img: Ảnh xám (H, W) hoặc màu (H, W, C).
        angle_deg: Góc quay theo độ (ngược chiều kim đồng hồ).
        fill_val: Giá trị màu lấp đầy các vùng ngoài biên (thường là 255 cho nền biển số trắng).
    Returns:
        np.ndarray: Ảnh đã xoay cùng kích thước.
    """
    if abs(angle_deg) < 0.1:
        return img.copy()
        
    h, w = img.shape[:2]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    
    rad = np.radians(angle_deg)
    cos_a = np.cos(rad)
    sin_a = np.sin(rad)
    
    # Lưới tọa độ ảnh đích
    y_dst, x_dst = np.indices((h, w), dtype=np.float32)
    
    x_shift = x_dst - cx
    y_shift = y_dst - cy
    
    # Tọa độ nguồn (nghịch đảo của ma trận xoay góc angle_deg)
    src_x = cos_a * x_shift + sin_a * y_shift + cx
    src_y = -sin_a * x_shift + cos_a * y_shift + cy
    
    # Lọc các điểm nằm trong biên ảnh gốc
    valid = (src_x >= 0) & (src_x <= w - 1) & (src_y >= 0) & (src_y <= h - 1)
    
    # Kẹp tọa độ để không bị IndexError khi nội suy các điểm ngoài biên
    src_x_clamped = np.clip(src_x, 0, w - 1)
    src_y_clamped = np.clip(src_y, 0, h - 1)
    
    # Tọa độ 4 điểm góc cho nội suy song tuyến
    x1 = np.floor(src_x_clamped).astype(np.int32)
    x2 = np.clip(x1 + 1, 0, w - 1)
    y1 = np.floor(src_y_clamped).astype(np.int32)
    y2 = np.clip(y1 + 1, 0, h - 1)
    
    dx = (src_x_clamped - x1).astype(np.float32)
    dy = (src_y_clamped - y1).astype(np.float32)
    
    # Xử lý nội suy
    if img.ndim == 2:
        out = np.full((h, w), fill_val, dtype=np.uint8)
        
        q11 = img[y1, x1].astype(np.float32)
        q21 = img[y1, x2].astype(np.float32)
        q12 = img[y2, x1].astype(np.float32)
        q22 = img[y2, x2].astype(np.float32)
        
        val = (q11 * (1.0 - dx) * (1.0 - dy) +
               q21 * dx * (1.0 - dy) +
               q12 * (1.0 - dx) * dy +
               q22 * dx * dy)
               
        out[valid] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
        return out
    else:
        c = img.shape[2]
        out = np.full((h, w, c), fill_val, dtype=np.uint8)
        for ch in range(c):
            channel = img[:, :, ch]
            q11 = channel[y1, x1].astype(np.float32)
            q21 = channel[y1, x2].astype(np.float32)
            q12 = channel[y2, x1].astype(np.float32)
            q22 = channel[y2, x2].astype(np.float32)
            
            val = (q11 * (1.0 - dx) * (1.0 - dy) +
                   q21 * dx * (1.0 - dy) +
                   q12 * (1.0 - dx) * dy +
                   q22 * dx * dy)
                   
            out[valid, ch] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
        return out


def shear_vertical_image(
    img: np.ndarray,
    angle_deg: float,
    fill_val: int = 255
) -> np.ndarray:
    """
    Nắn biến dạng trượt phối cảnh dọc (Vertical Perspective Shear) quanh tâm bằng phương pháp
    Inverse Mapping và Nội suy Song tuyến (Bilinear Interpolation) 100% NumPy.
    
    Nguyên lý:
      Khi biển số xe 2 dòng được chụp từ góc nhìn 3/4 của xe, mặt phẳng biển số bị nghiêng
      so với trục quang của camera khiến đường chân chữ bị dốc chéo (slanted baseline).
      Tuy nhiên, các nét ký tự thẳng đứng (upright strokes) vẫn duy trì hướng thẳng đứng
      do trục quang máy ảnh tương đối nằm ngang.
      
      Nếu dùng phép xoay Affine cứng (rigid rotation) sẽ làm nghiêng toàn bộ các nét ký tự
      thành góc 20°-25°, gây nhận diện sai hoàn toàn ở tầng OCR (ví dụ 7 -> 1, 0 -> 9).
      Phép trượt dọc (Vertical Shear) san phẳng đường chân chữ mà BẢO TOÀN 100% độ thẳng đứng
      của các nét ký tự.
    
    Args:
        img: Ảnh xám (H, W) hoặc màu (H, W, C).
        angle_deg: Góc dốc (độ), cùng quy ước với rot_angle của estimate_skew_angle_projection.
        fill_val: Màu nền lấp đầy ngoài biên.
    Returns:
        np.ndarray: Ảnh đã nắn trượt dọc.
    """
    if abs(angle_deg) < 0.1:
        return img.copy()
        
    h, w = img.shape[:2]
    rad = np.radians(angle_deg)
    tan_a = np.tan(rad)
    extra_h = int(np.ceil(abs(tan_a) * w))
    pad_y = extra_h // 2 + 5
    pad_x = 5
    
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)) if img.ndim == 3 else ((pad_y, pad_y), (pad_x, pad_x)), mode='edge')
    hp, wp = padded.shape[:2]
    cx = (wp - 1) / 2.0
    
    yo, xo = np.indices((hp, wp), dtype=np.float32)
    # Quy ước: rot_angle âm (nghiêng dốc xuống bên phải) -> nội suy từ tọa độ nguồn phía dưới: yi = yo - tan_a * (xo - cx)
    yi = yo - tan_a * (xo - cx)
    xi = xo
    
    x0 = np.clip(np.floor(xi).astype(np.int32), 0, wp - 1)
    x1 = np.clip(x0 + 1, 0, wp - 1)
    y0 = np.clip(np.floor(yi).astype(np.int32), 0, hp - 1)
    y1 = np.clip(y0 + 1, 0, hp - 1)
    
    valid = (xi >= 0) & (xi <= wp - 1) & (yi >= 0) & (yi <= hp - 1)
    dx = (xi - x0)
    dy = (yi - y0)
    
    out = np.full_like(padded, fill_val)
    if img.ndim == 3:
        for c in range(3):
            q11 = padded[y0, x0, c]
            q21 = padded[y0, x1, c]
            q12 = padded[y1, x0, c]
            q22 = padded[y1, x1, c]
            val = (q11 * (1.0 - dx) * (1.0 - dy) +
                   q21 * dx * (1.0 - dy) +
                   q12 * (1.0 - dx) * dy +
                   q22 * dx * dy)
            out[valid, c] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
    else:
        q11 = padded[y0, x0]
        q21 = padded[y0, x1]
        q12 = padded[y1, x0]
        q22 = padded[y1, x1]
        val = (q11 * (1.0 - dx) * (1.0 - dy) +
               q21 * dx * (1.0 - dy) +
               q12 * (1.0 - dx) * dy +
               q22 * dx * dy)
        out[valid] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
        
    return out[pad_y:-pad_y, pad_x:-pad_x]


def find_homography_4pts(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Tính ma trận Homography 3x3 từ 4 cặp điểm tương ứng bằng thuật toán DLT (Direct Linear Transformation).
    Giải hệ phương trình thuần nhất A * h = 0 bằng SVD (Singular Value Decomposition).
    
    Args:
        src_pts: np.ndarray shape (4, 2) tọa độ [x, y].
        dst_pts: np.ndarray shape (4, 2) tọa độ [x, y].
    Returns:
        np.ndarray shape (3, 3) ma trận Homography chuẩn hóa h_33 = 1.
    """
    A = []
    for i in range(4):
        x, y = src_pts[i]
        u, v = dst_pts[i]
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.array(A, dtype=np.float64)
    
    # Giải SVD: A = U * S * V^T, nghiệm h là cột cuối của V (hàng cuối của Vt)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape((3, 3))
    
    if abs(H[2, 2]) > 1e-9:
        H = H / H[2, 2]
    return H


def perspective_warp(
    img: np.ndarray,
    src_pts: np.ndarray,
    target_size: Tuple[int, int],
    fill_val: int = 255
) -> np.ndarray:
    """
    Nắn phối cảnh biển số từ 4 góc tứ giác về hình chữ nhật chuẩn.
    Sử dụng ma trận nghịch đảo Homography và Nội suy Song tuyến.
    
    Args:
        img: Ảnh nguồn.
        src_pts: 4 điểm góc của biển số theo thứ tự [top-left, top-right, bottom-right, bottom-left].
        target_size: (target_width, target_height).
        fill_val: Màu nền ngoài biên.
    Returns:
        np.ndarray: Ảnh hình chữ nhật nắn thẳng.
    """
    tw, th = target_size
    dst_pts = np.array([
        [0, 0],
        [tw - 1, 0],
        [tw - 1, th - 1],
        [0, th - 1]
    ], dtype=np.float64)
    
    # Tính Homography từ src sang dst
    H = find_homography_4pts(src_pts.astype(np.float64), dst_pts)
    
    # Nghịch đảo H để làm inverse mapping
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return img.copy()
        
    # Tạo lưới tọa độ đích
    y_dst, x_dst = np.indices((th, tw), dtype=np.float64)
    ones = np.ones_like(x_dst)
    
    dst_homogeneous = np.stack([x_dst.ravel(), y_dst.ravel(), ones.ravel()], axis=0) # (3, th*tw)
    src_homogeneous = H_inv @ dst_homogeneous
    
    w_coord = src_homogeneous[2, :]
    w_coord[np.abs(w_coord) < 1e-9] = 1e-9
    
    src_x = (src_homogeneous[0, :] / w_coord).reshape((th, tw))
    src_y = (src_homogeneous[1, :] / w_coord).reshape((th, tw))
    
    sh, sw = img.shape[:2]
    valid = (src_x >= 0) & (src_x <= sw - 1) & (src_y >= 0) & (src_y <= sh - 1)
    
    # Nội suy song tuyến
    src_x_clamped = np.clip(src_x, 0, sw - 1)
    src_y_clamped = np.clip(src_y, 0, sh - 1)
    x1 = np.floor(src_x_clamped).astype(np.int32)
    x2 = np.clip(x1 + 1, 0, sw - 1)
    y1 = np.floor(src_y_clamped).astype(np.int32)
    y2 = np.clip(y1 + 1, 0, sh - 1)
    
    dx = (src_x_clamped - x1).astype(np.float32)
    dy = (src_y_clamped - y1).astype(np.float32)
    
    if img.ndim == 2:
        out = np.full((th, tw), fill_val, dtype=np.uint8)
        q11 = img[y1, x1].astype(np.float32)
        q21 = img[y1, x2].astype(np.float32)
        q12 = img[y2, x1].astype(np.float32)
        q22 = img[y2, x2].astype(np.float32)
        
        val = (q11 * (1.0 - dx) * (1.0 - dy) +
               q21 * dx * (1.0 - dy) +
               q12 * (1.0 - dx) * dy +
               q22 * dx * dy)
        out[valid] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
        return out
    else:
        c = img.shape[2]
        out = np.full((th, tw, c), fill_val, dtype=np.uint8)
        for ch in range(c):
            channel = img[:, :, ch]
            q11 = channel[y1, x1].astype(np.float32)
            q21 = channel[y1, x2].astype(np.float32)
            q12 = channel[y2, x1].astype(np.float32)
            q22 = channel[y2, x2].astype(np.float32)
            
            val = (q11 * (1.0 - dx) * (1.0 - dy) +
                   q21 * dx * (1.0 - dy) +
                   q12 * (1.0 - dx) * dy +
                   q22 * dx * dy)
            out[valid, ch] = np.clip(np.round(val[valid]), 0, 255).astype(np.uint8)
        return out


def deskew_plate(img: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Quy trình tự động nắn thẳng ảnh biển số:
      1. Tiền xử lý + Nhị phân hóa Otsu
      2. Tách viền khung trước khi quét góc để tránh viền nẹp inox đánh lừa góc nghiêng
      3. Quét góc nghiêng bằng Projection Profile Variance
      4. Xoay / Trượt ảnh về góc thẳng:
         - Biển 2 dòng (AR < 1.85): dùng Vertical Shear để bảo toàn độ thẳng đứng của các nét ký tự
         - Biển 1 dòng (AR >= 1.85): dùng Rigid Rotation quanh tâm
    
    Args:
        img: Ảnh biển số đã cắt (crop).
    Returns:
        (straight_img, estimated_angle)
    """
    from src.binarization import otsu_threshold
    from src.segmentation import clear_border_artifacts
    
    gray = rgb_to_gray(img) if img.ndim == 3 else img
    _, bin_img = otsu_threshold(gray, invert=True)
    if np.mean(bin_img > 0) > 0.55:
        bin_img = (255 - bin_img).astype(np.uint8)
    bin_img = clear_border_artifacts(bin_img)
    
    rot_angle = estimate_skew_angle_projection(bin_img, angle_range=(-28.0, 28.0), step=0.5)
    skew_angle = -rot_angle
    if abs(rot_angle) < 0.1:
        return img, 0.0
        
    # Tính màu nền thực tế của biển số từ 4 góc để hỗ trợ cả biển trắng, biển vàng, biển xanh
    if img.ndim == 3:
        corners = np.concatenate([
            img[:4, :4].reshape(-1, img.shape[-1]),
            img[:4, -4:].reshape(-1, img.shape[-1]),
            img[-4:, :4].reshape(-1, img.shape[-1]),
            img[-4:, -4:].reshape(-1, img.shape[-1])
        ], axis=0)
        bg_val = int(np.median(corners))
    else:
        corners = np.concatenate([
            img[:4, :4].flatten(),
            img[:4, -4:].flatten(),
            img[-4:, :4].flatten(),
            img[-4:, -4:].flatten()
        ])
        bg_val = int(np.median(corners))

    h_img, w_img = img.shape[:2]
    ar = w_img / float(max(h_img, 1))

    # Với biển 2 dòng (AR < 1.85), góc nghiêng từ góc chụp 3/4 gây ra biến dạng trượt phối cảnh dọc.
    # Dùng Vertical Shear để san phẳng đường chân chữ mà bảo toàn 100% độ thẳng đứng của nét ký tự.
    if ar < 1.85:
        straightened = shear_vertical_image(img, rot_angle, fill_val=bg_val)
        return straightened, skew_angle

    pad = int(max(img.shape[:2]) * 0.12)
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode='edge') if img.ndim == 3 else np.pad(img, ((pad, pad), (pad, pad)), mode='edge')
    rotated = rotate_image(padded, rot_angle, fill_val=bg_val)
    # Cắt bỏ phần đệm viền ngoài để giữ nguyên kích thước và tỉ lệ chuẩn của biển
    unpadded = rotated[pad:-pad, pad:-pad]
    return unpadded, skew_angle
