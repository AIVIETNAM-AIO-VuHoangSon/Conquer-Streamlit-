"""Kiểm tra dữ liệu đầu vào cho các hàm Loss hồi quy."""

import math


def is_number(val) -> bool:
    """Kiểm tra giá trị có phải số hợp lệ (int/float, loại trừ bool, NaN, Inf) """
    return (
        isinstance(val, (int, float)) # chỉ lấy các đầu vào là số nguyên hoặc số thực, không lấy kí tự , string ...
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def validate_1d(y_true: list, y_pred: list) -> None:
    """Kiểm tra hai danh sách 1D: đúng kiểu list, không rỗng, cùng độ dài và đều là số """
    if not isinstance(y_true, list) or not isinstance(y_pred, list):
        raise TypeError("Dữ liệu đầu vào phải là kiểu list.") # hàm raise dùng để dừng hàm khi đầu vào không thỏa mãn đk  
    if len(y_true) == 0 or len(y_pred) == 0: # len == 0 là trong list không có giá trị , tức rỗng 
        raise ValueError("Danh sách dữ liệu không được rỗng.")
    if len(y_true) != len(y_pred): #len != len là độ dài số lượng giá trị trong list ko bằng nhau 
        raise ValueError(
            f"Độ dài không khớp: y_true ({len(y_true)}) != y_pred ({len(y_pred)})."
        )
    for yt, yp in zip(y_true, y_pred):
        if not is_number(yt) or not is_number(yp):
            raise TypeError(
                "Mọi phần tử phải là số hợp lệ (int/float, không chứa chữ, bool, NaN, Inf)."
            )

def nhap_du_lieu_test(thong_bao: str) -> list:
    """Đọc dữ liệu từ bàn phím (giữ cả chữ, bool, nan, inf) để kiểm tra bộ lọc validator."""
    chuoi = input(thong_bao)
    cac_tu = chuoi.replace(",", " ").split()

    danh_sach = []
    for tu in cac_tu:
        if tu.lower() == "true":
            danh_sach.append(True)
        elif tu.lower() == "false":
            danh_sach.append(False)
        else:
            try:
                danh_sach.append(float(tu))
            except ValueError:
                # Giữ nguyên dạng chuỗi để hàm validate_1d tự kiểm tra và ném TypeError
                danh_sach.append(tu)

    return danh_sach
if __name__ == "__main__":
    try:
        y_true = nhap_du_lieu_test("Nhập y_true (cách nhau bằng dấu cách): ")
        y_pred = nhap_du_lieu_test("Nhập y_pred (cách nhau bằng dấu cách): ")

        validate_1d(y_true, y_pred)
        print("-> HỢP LỆ! Dữ liệu đạt chuẩn:", y_true, "và", y_pred)

    except (ValueError, TypeError) as err:
        print("-> BẮT LỖI THÀNH CÔNG:", err)