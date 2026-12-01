"""Kiểm thử độ chính xác của các hàm Loss (so với NumPy) và kiểm tra ca biên."""

import numpy as np
from loss_functions import (
    mse_loss,
    mse_derivative,
    mae_loss,
    mae_derivative,
    huber_loss,
    huber_derivative,
    rmse_loss,
    r2_score,
)
# Trình tự của TEST LOSS từ trên xuống : 
# B1 : ở hàm nhập danh sách sẽ chuyển chuỗi nhập thành list số 
# B2 : sẽ tạo hàm chấm điểm với Numpy ,
#      ta sẽ kiểm tra đạo hàm xem có chính xác không bằng cách sử dụng công thức giải tích đạo hàm định nghĩa 
# B3 : xây dựng một hàm dùng để gom lại các dữ liệu bẩn (các dữ liệu ko phải list số) vào để xác nhận rằng không có dữ liệu bẩn nào lọt qua được 


# Bước 1 
# Khi nhập input đầu vào thì chuỗi ở dạng str; cần phải ép kiểu để ra dạng chuỗi số 
def nhap_danh_sach(thong_bao: str) -> list:
    """Đọc một dòng số từ bàn phím (cách nhau bằng dấu cách hoặc dấu phẩy) thành list float."""
    chuoi_nhap = input(thong_bao)
    cac_tu = chuoi_nhap.replace(",", " ").split() # chuyển toàn bộ dấu phẩy thành dấu cách và cắt chuỗi các khoảng trắng bằng dãy con 

    danh_sach = []
    for tu in cac_tu:
        so = float(tu)
        danh_sach.append(so)

    return danh_sach

# Bước 2 
def tinh_dao_ham_so(ham_loss, y_true: list, y_pred: list, delta=None, h: float = 1e-6) -> list:
    """Tính đạo hàm xấp xỉ bằng sai phân trung tâm: (L(y_pred + h) - L(y_pred - h)) / (2h)."""
    grads = []
    n = len(y_pred)

    for i in range(n):
        yp_cong = list(y_pred)
        yp_tru = list(y_pred)
        yp_cong[i] += h
        yp_tru[i] -= h

        if delta is None:
            loss_cong = ham_loss(y_true, yp_cong)
            loss_tru = ham_loss(y_true, yp_tru)
        else:
            loss_cong = ham_loss(y_true, yp_cong, delta)
            loss_tru = ham_loss(y_true, yp_tru, delta)

        grad_i = (loss_cong - loss_tru) / (2.0 * h)
        grads.append(grad_i)

    return grads


def sai_so_dao_ham_lon_nhat(grad_tu_code: list, grad_so: list) -> float:
    """Tìm độ lệch lớn nhất giữa danh sách đạo hàm giải tích và đạo hàm số."""
    max_diff = 0.0
    for g1, g2 in zip(grad_tu_code, grad_so):
        diff = abs(g1 - g2)
        if diff > max_diff:
            max_diff = diff
    return max_diff

# So sánh với numpy xem có sai số nhiều không 
def doi_chieu_voi_numpy(y_true: list, y_pred: list, delta: float) -> None:
    """So sánh kết quả các hàm tự code với công thức chuẩn của NumPy."""
    yt_np = np.array(y_true, dtype=float)
    yp_np = np.array(y_pred, dtype=float)

    # 1. Tính giá trị chuẩn bằng NumPy
    np_mse = float(np.mean((yt_np - yp_np) ** 2))
    np_mae = float(np.mean(np.abs(yt_np - yp_np)))
    err_np = np.abs(yt_np - yp_np)
    np_huber = float(
        np.mean(np.where(err_np <= delta, 0.5 * (err_np ** 2), delta * (err_np - 0.5 * delta)))
    )
    np_rmse = float(np.sqrt(np_mse))

    # 2. Tính giá trị bằng hàm tự viết
    my_mse = mse_loss(y_true, y_pred)
    my_mae = mae_loss(y_true, y_pred)
    my_huber = huber_loss(y_true, y_pred, delta)
    my_rmse = rmse_loss(y_true, y_pred)

    # 3. In bảng so sánh
    print("\n" + "=" * 68)
    print(f"{'Hàm / Metric':<18} | {'Tự code':>12} | {'NumPy chuẩn':>12} | {'Sai số tuyệt đối':>16}")
    print("-" * 68)

    danh_sach_ket_qua = [
        ("MSE", my_mse, np_mse),
        ("MAE", my_mae, np_mae),
        (f"Huber (d={delta})", my_huber, np_huber),
        ("RMSE", my_rmse, np_rmse),
    ]

    for ten, gia_tri_code, gia_tri_np in danh_sach_ket_qua:
        sai_so = abs(gia_tri_code - gia_tri_np)
        print(f"{ten:<18} | {gia_tri_code:>12.6f} | {gia_tri_np:>12.6f} | {sai_so:>16.2e}")

    # Riêng R2 Score xử lý riêng trường hợp toàn bộ y_true giống nhau
    try:
        my_r2 = r2_score(y_true, y_pred)
        ss_res = float(np.sum((yt_np - yp_np) ** 2))
        ss_tot = float(np.sum((yt_np - np.mean(yt_np)) ** 2))
        np_r2 = 1.0 - (ss_res / ss_tot)
        print(f"{'R2 Score':<18} | {my_r2:>12.6f} | {np_r2:>12.6f} | {abs(my_r2 - np_r2):>16.2e}")
    except ValueError:
        print(f"{'R2 Score':<18} | {'N/A (y_true hằng số)':>46}")

    print("=" * 68)

    # 4. Kiểm tra đạo hàm tự code so với đạo hàm sai phân số
    err_dmse = sai_so_dao_ham_lon_nhat(
        mse_derivative(y_true, y_pred),
        tinh_dao_ham_so(mse_loss, y_true, y_pred),
    )
    err_dmae = sai_so_dao_ham_lon_nhat(
        mae_derivative(y_true, y_pred),
        tinh_dao_ham_so(mae_loss, y_true, y_pred),
    )
    err_dhuber = sai_so_dao_ham_lon_nhat(
        huber_derivative(y_true, y_pred, delta),
        tinh_dao_ham_so(huber_loss, y_true, y_pred, delta),
    )

    print("\n--- KIỂM TRA ĐẠO HÀM (SO VỚI SAI PHÂN SỐ) ---")
    print("Đạo hàm MSE  :", mse_derivative(y_true, y_pred), f"(lệch tối đa: {err_dmse:.2e})")
    print("Đạo hàm MAE  :", mae_derivative(y_true, y_pred), f"(lệch tối đa: {err_dmae:.2e})")
    print("Đạo hàm Huber:", huber_derivative(y_true, y_pred, delta), f"(lệch tối đa: {err_dhuber:.2e})")

# Bước 3 
def kiem_tra_ca_bien() -> None:
    """Tự động kiểm tra các tình huống dữ liệu lỗi để đảm bảo validator hoạt động đúng."""
    cac_ca_loi = [
        ("Danh sách rỗng", [], []),
        ("Lệch độ dài", [1.0, 2.0], [1.0]),
        ("Chứa chuỗi ký tự", [1.0, "abc"], [1.0, 2.0]),
        ("Chứa kiểu bool", [1.0, True], [1.0, 2.0]),
        ("Chứa NaN", [1.0, float("nan")], [1.0, 2.0]),
        ("Chứa Inf", [1.0, float("inf")], [1.0, 2.0]),
    ]

    for ten_ca, yt, yp in cac_ca_loi:
        da_bat_loi = False
        try:
            mse_loss(yt, yp)
        except (ValueError, TypeError):
            da_bat_loi = True

        if not da_bat_loi:
            raise AssertionError(f"Thất bại ở ca biên: {ten_ca}")

    # Kiểm tra riêng delta <= 0 ở Huber Loss
    da_bat_loi_delta = False
    try:
        huber_loss([1.0, 2.0], [1.5, 2.5], delta=0.0)
    except ValueError:
        da_bat_loi_delta = True

    if not da_bat_loi_delta:
        raise AssertionError("Thất bại ở ca biên: delta <= 0")

    print("[PASS] Toàn bộ ca biên (rỗng, lệch độ dài, chuỗi, bool, NaN, Inf, delta<=0) đều đạt!")


if __name__ == "__main__":
    try:
        y_true = nhap_danh_sach("Nhập y_true (cách nhau bằng dấu cách): ")
        y_pred = nhap_danh_sach("Nhập y_pred (cách nhau bằng dấu cách): ")
        delta = float(input("Nhập delta cho Huber Loss (vd 1.0): "))

        doi_chieu_voi_numpy(y_true, y_pred, delta)
        kiem_tra_ca_bien()

    except (ValueError, TypeError) as err:
        print("Lỗi dữ liệu nhập vào:", err)