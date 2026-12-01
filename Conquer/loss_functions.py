"""Cài đặt từ đầu các hàm Loss hồi quy (MSE, MAE, Huber) và metric (RMSE, R2)."""

import math
from validators import is_number, validate_1d


def mse_loss(y_true: list, y_pred: list) -> float:
    """Mean Squared Error (MSE): (1/n) * sum((y_true - y_pred)^2)."""
    validate_1d(y_true, y_pred)
    n = len(y_true)

    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        total += (yt - yp) ** 2

    return total / n


def mse_derivative(y_true: list, y_pred: list) -> list:
    """Đạo hàm bậc 1 của MSE theo từng y_pred: (2/n) * (y_pred - y_true)."""
    validate_1d(y_true, y_pred)
    n = len(y_true)

    grads = []
    for yt, yp in zip(y_true, y_pred):
        grad = (2.0 / n) * (yp - yt)
        grads.append(grad)

    return grads


def mae_loss(y_true: list, y_pred: list) -> float:
    """Mean Absolute Error (MAE): (1/n) * sum(|y_true - y_pred|)."""
    validate_1d(y_true, y_pred)
    n = len(y_true)

    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        total += abs(yt - yp)

    return total / n


def mae_derivative(y_true: list, y_pred: list) -> list:
    """Đạo hàm bậc 1 của MAE theo từng y_pred (quy ước bằng 0 tại y_pred == y_true)."""
    validate_1d(y_true, y_pred)
    n = len(y_true)

    grads = []
    for yt, yp in zip(y_true, y_pred):
        diff = yp - yt
        if diff > 0:
            grads.append(1.0 / n)
        elif diff < 0:
            grads.append(-1.0 / n)
        else:
            grads.append(0.0)

    return grads


def huber_loss(y_true: list, y_pred: list, delta: float = 1.0) -> float:
    """Huber Loss: mượt như MSE khi |e| <= delta và bền nhiễu như MAE khi |e| > delta."""
    validate_1d(y_true, y_pred)
    if not is_number(delta) or delta <= 0:
        raise ValueError("Tham số delta phải là số dương (> 0).")

    n = len(y_true)
    total = 0.0
    for yt, yp in zip(y_true, y_pred):
        e = abs(yp - yt)
        if e <= delta:
            total += 0.5 * (e ** 2)
        else:
            total += delta * (e - 0.5 * delta)

    return total / n


def huber_derivative(y_true: list, y_pred: list, delta: float = 1.0) -> list:
    """Đạo hàm bậc 1 của Huber Loss theo từng y_pred."""
    validate_1d(y_true, y_pred)
    if not is_number(delta) or delta <= 0:
        raise ValueError("Tham số delta phải là số dương (> 0).")

    n = len(y_true)
    grads = []
    for yt, yp in zip(y_true, y_pred):
        diff = yp - yt
        if abs(diff) <= delta:
            grads.append(diff / n)
        else:
            sign = 1.0 if diff > 0 else -1.0
            grads.append((delta * sign) / n)

    return grads


def rmse_loss(y_true: list, y_pred: list) -> float:
    """Root Mean Squared Error (RMSE): sqrt(MSE)."""
    return math.sqrt(mse_loss(y_true, y_pred))


def r2_score(y_true: list, y_pred: list) -> float:
    """Hệ số xác định R^2 Score: 1 - SS_res / SS_tot."""
    validate_1d(y_true, y_pred)
    n = len(y_true)

    # B1: Tính giá trị trung bình của y_true
    y_sum = 0.0
    for yt in y_true:
        y_sum += yt
    y_mean = y_sum / n

    # B2 Tính tổng bình phương sai số (ss_res) và tổng phương sai (ss_tot)
    ss_res = 0.0
    ss_tot = 0.0
    for yt, yp in zip(y_true, y_pred):
        ss_res += (yt - yp) ** 2
        ss_tot += (yt - y_mean) ** 2

    if ss_tot == 0.0:
        raise ValueError("Không thể tính R^2 khi toàn bộ y_true giống hệt nhau.")

    return 1.0 - (ss_res / ss_tot)


def nhap_danh_sach(thong_bao: str) -> list:
    """Đọc một dòng số từ bàn phím (cách nhau bằng dấu cách hoặc dấu phẩy) thành list float."""
    chuoi_nhap = input(thong_bao)
    # Đổi dấu phẩy thành dấu cách để dù nhập "1 2 3" hay "1, 2, 3" đều tách được
    cac_tu = chuoi_nhap.replace(",", " ").split()

    danh_sach = []
    for tu in cac_tu:
        so = float(tu)
        danh_sach.append(so)

    return danh_sach


if __name__ == "__main__":
    try:
        y_true = nhap_danh_sach("Nhập y_true (cách nhau bằng dấu cách): ")
        y_pred = nhap_danh_sach("Nhập y_pred (cách nhau bằng dấu cách): ")
        delta = float(input("Nhập delta cho Huber Loss (vd 1.0): "))

        print("\n--- KẾT QUẢ TÍNH TOÁN ---")
        print("MSE          :", mse_loss(y_true, y_pred))
        print("Đạo hàm MSE  :", mse_derivative(y_true, y_pred))
        print("MAE          :", mae_loss(y_true, y_pred))
        print("Đạo hàm MAE  :", mae_derivative(y_true, y_pred))
        print("Huber        :", huber_loss(y_true, y_pred, delta))
        print("Đạo hàm Huber:", huber_derivative(y_true, y_pred, delta))
        print("RMSE         :", rmse_loss(y_true, y_pred))
        print("R2 Score     :", r2_score(y_true, y_pred))

    except (ValueError, TypeError) as err:
        print("Lỗi dữ liệu nhập vào:", err)