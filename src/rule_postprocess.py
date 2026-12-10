"""
Module hậu xử lý theo luật quy chuẩn biển số xe Việt Nam (Thông tư 24/2023/TT-BCA).
Gồm:
  - Bảng ánh xạ chuyển đổi các ký tự dễ nhầm lẫn (Character Ambiguity Mapping):
      Số nhầm thành chữ: 0<->D, 8<->B, 5<->S, 1<->I/T, 2<->Z, 4<->A, 6<->G
  - Phân tích cú pháp biển 1 dòng và 2 dòng
  - Tự động sửa lỗi dựa trên vị trí cú pháp bắt buộc
  - Định dạng chuỗi hiển thị chuẩn (có dấu gạch ngang và dấu chấm)
"""

from typing import List, Dict, Tuple, Any, Optional
import re

# Bảng mã 63 tỉnh thành Việt Nam hợp lệ
VALID_PROVINCE_CODES = {
    "11": "Cao Bằng", "12": "Lạng Sơn", "14": "Quảng Ninh", "15": "Hải Phòng", "16": "Hải Phòng",
    "17": "Thái Bình", "18": "Nam Định", "19": "Phú Thọ", "20": "Thái Nguyên", "21": "Yên Bái",
    "22": "Tuyên Quang", "23": "Hà Giang", "24": "Lào Cai", "25": "Lai Châu", "26": "Sơn La",
    "27": "Điện Biên", "28": "Hòa Bình", "29": "Hà Nội", "30": "Hà Nội", "31": "Hà Nội",
    "32": "Hà Nội", "33": "Hà Nội", "40": "Hà Nội", "34": "Hải Dương", "35": "Ninh Bình",
    "36": "Thanh Hóa", "37": "Nghệ An", "38": "Hà Tĩnh", "43": "Đà Nẵng", "47": "Đắk Lắk",
    "48": "Đắk Nông", "49": "Lâm Đồng", "50": "TP.HCM", "51": "TP.HCM", "52": "TP.HCM",
    "53": "TP.HCM", "54": "TP.HCM", "55": "TP.HCM", "56": "TP.HCM", "57": "TP.HCM",
    "58": "TP.HCM", "59": "TP.HCM", "41": "TP.HCM", "60": "Đồng Nai", "61": "Bình Dương",
    "62": "Long An", "63": "Tiền Giang", "64": "Vĩnh Long", "65": "Cần Thơ", "66": "Đồng Tháp",
    "67": "An Giang", "68": "Kiên Giang", "69": "Cà Mau", "70": "Tây Ninh", "71": "Bến Tre",
    "72": "Bà Rịa - Vũng Tàu", "73": "Quảng Bình", "74": "Quảng Trị", "75": "Thừa Thiên Huế",
    "76": "Quảng Ngãi", "77": "Bình Định", "78": "Phú Yên", "79": "Khánh Hòa", "81": "Gia Lai",
    "82": "Kon Tum", "83": "Sóc Trăng", "84": "Trà Vinh", "85": "Ninh Thuận", "86": "Bình Thuận",
    "88": "Vĩnh Phúc", "89": "Hưng Yên", "90": "Hà Nam", "92": "Quảng Nam", "93": "Bình Phước",
    "94": "Bạc Liêu", "95": "Hậu Giang", "97": "Bắc Kạn", "98": "Bắc Giang", "99": "Bắc Ninh"
}

# Các chữ cái cấm trong biển số xe dân sự Việt Nam (tránh nhầm với số 1, 0 và ký tự không có trong bảng chữ cái VN)
BANNED_CIVILIAN_LETTERS = {'I', 'J', 'O', 'Q', 'W'}

# Ánh xạ chữ cấm sang chữ hợp lệ
BANNED_TO_LEGAL_LETTER: Dict[str, str] = {
    'I': 'T', 'J': 'T', 'O': 'D', 'Q': 'D', 'W': 'M'
}

# Chữ nhầm thành số (khi vị trí bắt buộc là số)
LETTER_TO_DIGIT: Dict[str, str] = {
    'D': '0', 'O': '0', 'Q': '0', 'U': '0',
    'I': '1', 'L': '1', 'T': '1', 'J': '1',
    'Z': '2',
    'E': '3',
    'A': '4', 'K': '4', 'Y': '4',
    'S': '5',
    'G': '6', 'C': '6',
    'B': '8', 'H': '8', 'R': '8', 'W': '8',
    'P': '9'
}

# Số nhầm thành chữ (khi vị trí bắt buộc là chữ)
DIGIT_TO_LETTER: Dict[str, str] = {
    '0': 'D',
    '1': 'T',
    '2': 'Z',
    '3': 'E',
    '4': 'A',
    '5': 'S',
    '6': 'G',
    '8': 'B'
}


def to_digit(ch: str) -> str:
    """Ép ký tự về số nếu là chữ cái bị nhầm."""
    ch = ch.upper()
    if ch.isdigit():
        return ch
    return LETTER_TO_DIGIT.get(ch, ch)


def to_letter(ch: str) -> str:
    """Ép ký tự về chữ nếu là số bị nhầm, đồng thời loại bỏ chữ cấm."""
    ch = ch.upper()
    if ch in BANNED_CIVILIAN_LETTERS:
        return BANNED_TO_LEGAL_LETTER.get(ch, 'A')
    if ch.isalpha():
        return ch
    res = DIGIT_TO_LETTER.get(ch, ch)
    if res in BANNED_CIVILIAN_LETTERS:
        res = BANNED_TO_LEGAL_LETTER.get(res, 'A')
    return res


def correct_plate_string(
    raw_chars: List[str],
    layout: str = '1_line',
    top_k_candidates: Optional[List[List[Tuple[str, float]]]] = None,
    confidences: Optional[List[float]] = None,
    line1_count: Optional[int] = None
) -> Dict[str, Any]:
    """
    Áp dụng quy tắc cú pháp biển số Việt Nam (TT 24/2023/TT-BCA) kết hợp N-Best Beam Search & Sequence Consensus:
    
    1. Biển 1 dòng (Ô tô chuẩn: 7 hoặc 8 ký tự, ví dụ 30A12345 hoặc 51K98765):
       - Ký tự 0, 1: BẮT BUỘC là SỐ (mã tỉnh).
       - Ký tự 2: BẮT BUỘC là CHỮ (sê-ri A, B, C, D...).
       - Ký tự 3 (nếu có 8 ký tự và ký tự 3 là chữ): Chữ cái thứ 2 (xe con/tải đặc thù).
       - Tất cả các ký tự còn lại: BẮT BUỘC là SỐ (dãy 4 hoặc 5 số).
       
    2. Biển 2 dòng (Xe máy / ô tô vuông: thường 8 hoặc 9 ký tự, ví dụ 29E1 12345):
       - Dòng 1 (4 ký tự đầu):
           + Ký tự 0, 1: BẮT BUỘC là SỐ (mã tỉnh).
           + Ký tự 2: BẮT BUỘC là CHỮ (sê-ri xe).
           + Ký tự 3: Có thể là SỐ (ví dụ E1) hoặc CHỮ (ví dụ AB).
       - Dòng 2 (4 hoặc 5 ký tự sau):
           + TẤT CẢ BẮT BUỘC là SỐ.
           
    3. Mô hình Cú pháp & Thống kê chuỗi (Sequence Consensus Prior):
       - Nhận diện các mẫu số có tính lặp cao (ngũ quý / tứ quý).
       - Tự động thống nhất các vị trí phân vân giữa các cặp nhầm lẫn phổ biến (6 <-> 8).
    
    Args:
        raw_chars: Danh sách các ký tự nhận diện được (vd: ['3', 'D', '0', '1', '2', 'B', '4', '5'])
        layout: '1_line' hoặc '2_line'
        top_k_candidates: Danh sách Top-K ứng viên xác suất cho từng vị trí (nếu có)
        confidences: Danh sách độ tin cậy của từng ký tự
    Returns:
        dict chứa:
          'raw_text': chuỗi gốc chưa sửa,
          'corrected_text': chuỗi đã sửa theo luật,
          'formatted_text': chuỗi có gạch ngang và chấm,
          'province': tên tỉnh/thành phố nếu khớp mã tỉnh,
          'corrections': danh sách các vị trí đã được sửa đổi
    """
    cleaned = [c.upper() for c in raw_chars if c.isalnum()]
    raw_str = "".join(cleaned)
    n = len(cleaned)
    
    if n == 0:
        return {
            'raw_text': '',
            'corrected_text': '',
            'formatted_text': '',
            'province': 'Không xác định',
            'corrections': [],
            'is_reliable': False,
            'confidence_status': 'EMPTY'
        }
        
    # -------------------------------------------------------------
    # CỔNG TIN CẬY 1: KIỂM SOÁT ĐỘ DÀI KÝ TỰ (CHARACTER COUNT GATE)
    # Quy chuẩn biển số VN (Thông tư 24/2023/TT-BCA): hợp lệ chỉ từ 7 đến 9 ký tự.
    # Khi n < 7 hoặc n > 10: bị mất ký tự hoặc dính viền nặng.
    # Tuyệt đối KHÔNG tự ý suy diễn, ép đổi mã tỉnh hay gượng ép chuỗi thành biển giả!
    # -------------------------------------------------------------
    # Quy chuẩn biển số VN (Thông tư 24/2023/TT-BCA):
    # - Biển 2 dòng tối đa 9 ký tự (4 dòng trên + 5 dòng dưới)
    # - Biển 1 dòng tối đa 9 ký tự (cho qua 10 để cắt 1 ký tự rác cuối mép)
    max_allowed_len = 9 if layout == '2_line' else 10
    if n < 7 or n > max_allowed_len:
        return {
            'raw_text': raw_str,
            'corrected_text': raw_str,
            'formatted_text': f"{raw_str} (Không chắc chắn)",
            'province': 'Không chắc chắn (Độ dài chuỗi không hợp lệ)',
            'corrections': [f"Cảnh báo: Tách được {n} ký tự (chuẩn biển VN là 7-9 ký tự), không đủ tin cậy để hậu xử lý"],
            'is_reliable': False,
            'confidence_status': 'UNRELIABLE_LENGTH'
        }
        
    corrected = list(cleaned)
    corrections_log = []
    
    def pick_letter(idx: int, cur: str) -> str:
        if top_k_candidates and idx < len(top_k_candidates):
            for cand_ch, cand_p in top_k_candidates[idx]:
                if cand_ch.isalpha() and cand_ch not in BANNED_CIVILIAN_LETTERS and cand_p >= 0.15:
                    return cand_ch
        return to_letter(cur)

    def pick_digit(idx: int, cur: str) -> str:
        if top_k_candidates and idx < len(top_k_candidates):
            for cand_ch, cand_p in top_k_candidates[idx]:
                if cand_ch.isdigit() and cand_p >= 0.15:
                    return cand_ch
        return to_digit(cur)
    
    if layout == '1_line':
        # Vị trí 0 và 1: Phải là số (mã tỉnh)
        for i in [0, 1]:
            if i < n and not corrected[i].isdigit():
                fixed = pick_digit(i, corrected[i])
                if fixed != corrected[i]:
                    corrections_log.append(f"Vị trí {i} (mã tỉnh): đổi '{corrected[i]}' -> '{fixed}'")
                    corrected[i] = fixed
                    
        # Vị trí 2: Phải là chữ cái dân sự hợp lệ (loại trừ chữ cấm I, J, O, Q, W)
        if n > 2 and (not corrected[2].isalpha() or corrected[2] in BANNED_CIVILIAN_LETTERS):
            fixed = pick_letter(2, corrected[2])
            if fixed != corrected[2]:
                corrections_log.append(f"Vị trí 2 (sê-ri): đổi '{corrected[2]}' -> '{fixed}'")
                corrected[2] = fixed
                
        # Các vị trí sau đó: Thường từ vị trí 3 (hoặc 4) trở đi là số
        start_digits = 3
        if n >= 9 and corrected[3].isalpha():
            start_digits = 4
            
        for i in range(start_digits, n):
            if not corrected[i].isdigit():
                fixed = pick_digit(i, corrected[i])
                if fixed != corrected[i]:
                    corrections_log.append(f"Vị trí {i} (dãy số): đổi '{corrected[i]}' -> '{fixed}'")
                    corrected[i] = fixed

        # Tối ưu hóa thống kê chuỗi lặp (Sequence Consensus Prior)
        if n >= start_digits + 4:
            trailing = corrected[start_digits:]
            from collections import Counter
            counts = Counter(trailing)
            
            # Chỉ xét cặp nhầm lẫn hình học kinh điển giữa 6 và 8
            if len(trailing) == 5:
                if set(trailing).issubset({'6', '8'}) and counts.get('6', 0) >= 3:
                    for k in range(len(trailing)):
                        if trailing[k] == '8':
                            corrections_log.append(f"Tối ưu mẫu số lặp (ngũ quý 6): đổi '8' -> '6' tại vị trí {start_digits + k}")
                            corrected[start_digits + k] = '6'
                else:
                    most_c, c_count = counts.most_common(1)[0]
                    if c_count >= 4:
                        for k in range(1, len(trailing)):
                            if trailing[k] != most_c:
                                outlier = trailing[k]
                                pos_idx = start_digits + k
                                if (outlier, most_c) in {('6', '8'), ('8', '6'), ('0', '8'), ('8', '0'), ('1', '7'), ('7', '1')}:
                                    corrections_log.append(f"Tối ưu mẫu số lặp ({most_c}): đổi '{outlier}' -> '{most_c}' tại vị trí {pos_idx}")
                                    corrected[pos_idx] = most_c

        # Theo quy chuẩn VN (Thông tư 24/2023/TT-BCA):
        # Biển 1 dòng chuẩn 8 ký tự (29A-999.99) hoặc 9 ký tự đặc biệt (29AB-123.45).
        # Nếu n >= 10 mà vị trí 3 là SỐ, chắc chắn có ký tự thừa do artifact viền.
        # Nếu n == 9 mà vị trí 3 là SỐ: hợp lệ (biển 29A9-999.91 = 2+9+A+9+9+9+9+9+1).
        # Chỉ cắt khi ký tự cuối có box cực hẹp (đã lọc ở segmentation) HOẶC n >= 10.
        if n >= 10 and not corrected[3].isalpha():
            corrections_log.append(f"Loại bỏ ký tự thừa ở cuối biên do viền khung: '{corrected[-1]}'")
            corrected = corrected[:8]
            n = len(corrected)
                
    else:
        # Biển 2 dòng
        # Dòng 1: vị trí 0, 1 là số, vị trí 2 là chữ
        if n > 0 and not corrected[0].isdigit():
            fixed = pick_digit(0, corrected[0])
            if fixed != corrected[0]:
                corrections_log.append(f"Vị trí 0: '{corrected[0]}' -> '{fixed}'")
                corrected[0] = fixed
        if n > 1 and not corrected[1].isdigit():
            fixed = pick_digit(1, corrected[1])
            if fixed != corrected[1]:
                corrections_log.append(f"Vị trí 1: '{corrected[1]}' -> '{fixed}'")
                corrected[1] = fixed
        if n > 2 and (not corrected[2].isalpha() or corrected[2] in BANNED_CIVILIAN_LETTERS):
            fixed = pick_letter(2, corrected[2])
            if fixed != corrected[2]:
                corrections_log.append(f"Vị trí 2: '{corrected[2]}' -> '{fixed}'")
                corrected[2] = fixed
                
        # Xác định vị trí bắt đầu dòng 2:
        # Quy chuẩn biển số 2 dòng VN (TT 24/2023/TT-BCA): dòng 2 BẮT BUỘC có 4 hoặc 5 chữ số!
        # - n == 7: CHỈ hợp lệ với biển ô tô vuông 4 số (3 + 4, VD: 43A | 1234) -> start_line2 = 3
        #   (KHÔNG có biển xe máy 4 + 3 = 7 ký tự; nếu line1_count == 4 mà n == 7 là thiếu chữ số dòng 2!)
        # - n == 8 và line1_count == 4: biển xe máy 4 số (4 + 4, VD: 77-H9 | 0684) -> start_line2 = 4
        # - n == 8 và line1_count != 4: biển ô tô vuông 5 số (3 + 5, VD: 50H | 576.62) -> start_line2 = 3
        # - n == 9: biển xe máy 5 số (4 + 5, VD: 29-D2 | 399.99) -> start_line2 = 4
        if n == 7:
            is_car_square = True
            start_line2 = 3
        elif line1_count is not None and 3 <= line1_count <= 4:
            is_car_square = (line1_count == 3 and n == 8 and corrected[2].isalpha())
            start_line2 = line1_count
        else:
            is_car_square = (n == 8 and corrected[2].isalpha())
            start_line2 = 3 if is_car_square else 4

        # Với biển xe máy (dòng 1 có 4 ký tự: XX-Y# hoặc XX-YZ): vị trí 3 KHÔNG được chứa chữ cái cấm (I, J, O, Q, W)
        if start_line2 == 4 and n > 3 and corrected[3] in BANNED_CIVILIAN_LETTERS:
            fixed = pick_digit(3, corrected[3])
            if fixed != corrected[3]:
                corrections_log.append(f"Vị trí 3 (sê-ri dòng 1, loại chữ cấm): '{corrected[3]}' -> '{fixed}'")
                corrected[3] = fixed
        
        # Dòng 2: các ký tự từ start_line2 trở đi phải là số
        for i in range(start_line2, n):
            if not corrected[i].isdigit():
                fixed = pick_digit(i, corrected[i])
                if fixed != corrected[i]:
                    corrections_log.append(f"Vị trí {i} (dòng dưới): '{corrected[i]}' -> '{fixed}'")
                    corrected[i] = fixed

        # Tối ưu hóa thống kê chuỗi lặp dòng 2 (Sequence Consensus Prior)
        if n >= start_line2 + 4:
            trailing = corrected[start_line2:]
            from collections import Counter
            counts = Counter(trailing)
            
            if len(trailing) == 5:
                if set(trailing).issubset({'6', '8'}) and counts.get('6', 0) >= 3:
                    for k in range(1, len(trailing)):
                        if trailing[k] == '8':
                            corrections_log.append(f"Tối ưu mẫu số lặp (ngũ quý 6): đổi '8' -> '6' tại vị trí {start_line2 + k}")
                            corrected[start_line2 + k] = '6'
                else:
                    most_c, c_count = counts.most_common(1)[0]
                    if c_count >= 4:
                        for k in range(1, len(trailing)):
                            if trailing[k] != most_c:
                                outlier = trailing[k]
                                pos_idx = start_line2 + k
                                if (outlier, most_c) in {('6', '8'), ('8', '6'), ('0', '8'), ('8', '0'), ('1', '7'), ('7', '1')}:
                                    corrections_log.append(f"Tối ưu mẫu số lặp ({most_c}): đổi '{outlier}' -> '{most_c}' tại vị trí {pos_idx}")
                                    corrected[pos_idx] = most_c
                
    corrected_str = "".join(corrected)
    
    # Tính số lượng ký tự bị sửa đổi so với chuỗi gốc
    mutation_count = sum(1 for o, c in zip(cleaned, corrected[:len(cleaned)]) if o != c)
    mean_conf = float(sum(confidences) / len(confidences)) if confidences else 0.5
    
    is_reliable = True
    confidence_status = 'RELIABLE'
    
    # -------------------------------------------------------------
    # CỔNG TIN CẬY 2: SỐ LƯỢNG KÝ TỰ BỊ SỬA ĐỔI (MUTATION GATE)
    # Nếu phải sửa > 2 ký tự (hoặc > 25% chiều dài), hệ thống cảnh báo không chắc chắn
    # -------------------------------------------------------------
    if mutation_count > 2 or (mutation_count / float(n)) > 0.28:
        if mean_conf < 0.88 or mutation_count >= 3:
            is_reliable = False
            confidence_status = 'UNRELIABLE_MUTATIONS'
            corrections_log.append(f"Cảnh báo: Có {mutation_count}/{n} vị trí bị sửa đổi quy tắc, vượt ngưỡng tin cậy.")
    
    # Tra cứu và kiểm định mã tỉnh thành
    prov_code = corrected_str[:2]
    if len(corrected) >= 2 and prov_code not in VALID_PROVINCE_CODES:
        # CHỈ cho phép thử sửa 1 ký tự mã tỉnh khi:
        # - Chuỗi còn tin cậy và số ký tự bị sửa trước đó <= 1
        if mutation_count <= 1 and is_reliable:
            c0, c1 = corrected[0], corrected[1]
            p0 = confidences[0] if (confidences and len(confidences) > 0) else 0.5
            p1 = confidences[1] if (confidences and len(confidences) > 1) else 0.5
            digit_alternatives = {
                '2': ['7'], '7': ['2', '1'], '1': ['7'],
                '0': ['8', '9'], '8': ['0', '3'], '3': ['8'],
                '4': ['9'], '9': ['4', '8'], '5': ['6'], '6': ['5', '8']
            }
            # Thu thập các phương án mã tỉnh hợp lệ và chấm điểm theo xác suất đồng thời (Top-K * confidence)
            # Ưu tiên tuyệt đối ứng viên có xác suất cao từ mạng OCR thay vì ép đổi mù vị trí c1 trước!
            prov_candidates: List[Tuple[float, int, str]] = []  # (score, pos_changed, new_digit)
            if top_k_candidates and len(top_k_candidates) >= 2:
                for cand_ch, cand_p in top_k_candidates[0]:
                    if cand_ch.isdigit() and cand_ch != c0 and (cand_ch + c1) in VALID_PROVINCE_CODES:
                        prov_candidates.append((cand_p * p1, 0, cand_ch))
                for cand_ch, cand_p in top_k_candidates[1]:
                    if cand_ch.isdigit() and cand_ch != c1 and (c0 + cand_ch) in VALID_PROVINCE_CODES:
                        prov_candidates.append((p0 * cand_p, 1, cand_ch))

            # Fallback theo bảng ký tự tương đồng nếu Top-K chưa có mã tỉnh hợp lệ
            if not prov_candidates:
                # Đổi vị trí có độ tin cậy THẤP hơn trước
                for alt_c0 in digit_alternatives.get(c0, []):
                    if (alt_c0 + c1) in VALID_PROVINCE_CODES:
                        prov_candidates.append((0.05 * p1 * (1.0 - p0 + 0.1), 0, alt_c0))
                for alt_c1 in digit_alternatives.get(c1, []):
                    if (c0 + alt_c1) in VALID_PROVINCE_CODES:
                        prov_candidates.append((0.05 * p0 * (1.0 - p1 + 0.1), 1, alt_c1))

            if prov_candidates:
                prov_candidates.sort(key=lambda item: item[0], reverse=True)
                _, best_pos, best_digit = prov_candidates[0]
                old_code = f"{c0}{c1}"
                corrected[best_pos] = best_digit
                new_code = f"{corrected[0]}{corrected[1]}"
                corrections_log.append(f"Mã tỉnh: đổi '{old_code}' -> '{new_code}' ({VALID_PROVINCE_CODES[new_code]})")
                mutation_count += 1
                corrected_str = "".join(corrected)
                prov_code = corrected_str[:2]

    # Kiểm tra tính hợp lệ của mã tỉnh cuối cùng
    if prov_code not in VALID_PROVINCE_CODES:
        province_name = "Mã tỉnh chưa xác định"
        is_reliable = False
        if confidence_status == 'RELIABLE':
            confidence_status = 'UNRELIABLE_PROVINCE'
    else:
        province_name = VALID_PROVINCE_CODES[prov_code]

    # CỔNG TIN CẬY 3: KIỂM ĐỊNH CẤU TRÚC NGHIÊM NGẶT (STRICT STRUCTURAL GATE)
    # Sau khi hậu xử lý, mọi vị trí số bắt buộc PHẢI là chữ số, vị trí sê-ri PHẢI là chữ cái hợp lệ,
    # và số chữ số phần đuôi phải nằm trong chuẩn 4–5 số (không chấp nhận biển 2 dòng thiếu chữ số kiểu 4+3)
    tail_start = start_digits if layout == '1_line' else start_line2
    tail_chars = corrected[tail_start:]
    invalid_2line_4plus3 = (layout == '2_line' and n == 7 and line1_count == 4)
    banned_at_pos3 = (tail_start == 4 and n > 3 and corrected[3] in BANNED_CIVILIAN_LETTERS)
    struct_ok = (
        len(corrected) >= 7
        and not invalid_2line_4plus3
        and not banned_at_pos3
        and corrected[0].isdigit()
        and corrected[1].isdigit()
        and corrected[2].isalpha()
        and corrected[2] not in BANNED_CIVILIAN_LETTERS
        and 4 <= len(tail_chars) <= 5
        and all(ch.isdigit() for ch in tail_chars)
    )
    if not struct_ok:
        is_reliable = False
        if confidence_status == 'RELIABLE':
            confidence_status = 'UNRELIABLE_FORMAT'
            corrections_log.append("Cảnh báo: Chuỗi sau hậu xử lý vẫn vi phạm cấu trúc chữ/số của biển số Việt Nam.")

    # Định dạng hiển thị chuẩn
    formatted_str = format_plate_display(corrected, layout, line1_count=line1_count)
    if not is_reliable:
        formatted_str = f"{formatted_str} (Cần kiểm tra lại)"
    
    return {
        'raw_text': raw_str,
        'corrected_text': corrected_str,
        'formatted_text': formatted_str,
        'province': province_name if is_reliable else f"{province_name} (Không chắc chắn)",
        'corrections': corrections_log,
        'is_reliable': is_reliable,
        'confidence_status': confidence_status,
        'mutation_count': mutation_count
    }


def format_plate_display(
    chars: List[str],
    layout: str,
    line1_count: Optional[int] = None
) -> str:
    """
    Tạo định dạng chuỗi hiển thị chuẩn theo phong cách biển số xe Việt Nam:
      - Biển 1 dòng: 30A-123.45 (nếu 8 ký tự) hoặc 29A-1234 (nếu 7 ký tự)
      - Biển 2 dòng:
          + Ô tô vuông (3 + 5): 30G | 493.44
          + Xe máy 4 số (4 + 4): 77-H9 | 0684
          + Xe máy 5 số (4 + 5): 29-E1 | 123.45
    """
    s = "".join(chars)
    n = len(s)
    
    if layout == '1_line':
        if n == 8: # 29A12345 -> 29A-123.45
            return f"{s[:3]}-{s[3:6]}.{s[6:]}"
        elif n == 7: # 29A1234 -> 29A-1234
            return f"{s[:3]}-{s[3:]}"
        elif n == 9:
            if s[3].isalpha():  # 29AB12345 -> 29AB-123.45 (xe liên doanh / ngoại giao)
                return f"{s[:4]}-{s[4:7]}.{s[7:]}"
            else:  # 29A912345 -> 29A9-123.45 (biển 9 ký tự hợp lệ: mã tỉnh 2 số + sê-ri chữ + 1 số + 5 số)
                return f"{s[:4]}-{s[4:7]}.{s[7:]}"
        return s
    else:
        # Biển 2 dòng
        # TH 1: Biển ô tô vuông (Dòng trên 3 ký tự: 43A, dòng dưới 5 số: 722.47)
        if n == 8 and s[:2].isdigit() and s[2].isalpha() and line1_count != 4:
            line1 = s[:3]
            line2 = f"{s[3:6]}.{s[6:]}"
            return f"{line1} | {line2}"
        # TH 2: Biển xe máy (Dòng trên 4 ký tự: 77-H9 hoặc 29-E1, dòng dưới 4-5 số: 0684 hoặc 123.45)
        elif n >= 8:
            line1 = f"{s[:2]}-{s[2:4]}"
            num_part = s[4:]
            if len(num_part) == 5:
                line2 = f"{num_part[:3]}.{num_part[3:]}"
            else:
                line2 = num_part
            return f"{line1} | {line2}"
        elif n == 7:
            # Biển ô tô vuông 4 số (3 + 4, VD: 43A | 1234)
            return f"{s[:3]} | {s[3:]}"
        return s
