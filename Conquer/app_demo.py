"""Giao diện Streamlit dự đoán giá nhà theo thông số nhà và vị trí trung tâm thành phố, so sánh MSE, MAE, Huber."""

import io
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from loss_functions import (
    huber_derivative,
    huber_loss,
    mae_derivative,
    mae_loss,
    mse_derivative,
    mse_loss,
    r2_score,
    rmse_loss,
)

st.set_page_config(page_title="Dự đoán giá nhà & So sánh Loss", layout="wide")


def tao_bang_mau() -> pd.DataFrame:
    """Tạo bảng dữ liệu mẫu 12 căn nhà gồm thông số vật lý và vị trí trung tâm đô thị."""
    return pd.DataFrame(
        {
            "Dien_tich_m2": [42.0, 48.0, 55.0, 60.0, 68.0, 75.0, 80.0, 88.0, 95.0, 105.0, 115.0, 72.0],
            "So_phong": [3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 8.0, 5.0],
            "So_tang": [2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 4.0],
            "Cach_trung_tam_km": [11.0, 9.5, 8.2, 7.0, 6.0, 5.0, 4.2, 3.5, 2.6, 1.8, 1.2, 5.5],
            "Chi_so_trung_tam": [1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0, 3.0],
            "Gia_nha_ty": [3.2, 4.1, 4.9, 5.8, 6.6, 7.5, 8.6, 9.5, 11.0, 12.2, 13.5, 16.5],
        }
    )


def tach_chuoi_thanh_so(chuoi_nhap: str) -> list:
    """Chuyển chuỗi số gõ từ bàn phím (cách nhau dấu cách hoặc dấu phẩy) thành list float."""
    cac_tu = chuoi_nhap.replace(",", " ").split()
    danh_sach = []
    for i in range(len(cac_tu)):
        danh_sach.append(float(cac_tu[i]))
    return danh_sach


def chuan_hoa_cot(cot: list) -> tuple:
    """Chuẩn hóa Z-score từng cột về trung bình 0, độ lệch chuẩn 1 để Gradient Descent hội tụ ổn định."""
    n = len(cot)
    tong = 0.0
    for i in range(n):
        tong += cot[i]
    trung_binh = tong / n

    tong_binh_phuong = 0.0
    for i in range(n):
        lech = cot[i] - trung_binh
        tong_binh_phuong += lech * lech

    do_lech_chuan = math.sqrt(tong_binh_phuong / n)
    if do_lech_chuan == 0.0:
        do_lech_chuan = 1.0

    cot_chuan_hoa = []
    for i in range(n):
        cot_chuan_hoa.append((cot[i] - trung_binh) / do_lech_chuan)

    return cot_chuan_hoa, trung_binh, do_lech_chuan


def huan_luyen_gia_nha(
    X_raw: list,
    y_raw: list,
    loai_loss: str,
    lr: float = 0.05,
    epochs: int = 500,
    delta: float = 1.0,
) -> dict:
    """Huấn luyện Hồi quy tuyến tính đa biến bằng Gradient Descent dùng các hàm tự viết."""
    n = len(y_raw)
    so_dac_trung = len(X_raw[0])

    # Bước 1: Chuẩn hóa từng cột tham số X
    X_norm = []
    for i in range(n):
        X_norm.append([0.0] * so_dac_trung)

    x_means = []
    x_stds = []
    for j in range(so_dac_trung):
        cot_j = []
        for i in range(n):
            cot_j.append(X_raw[i][j])

        cot_j_norm, tb_j, std_j = chuan_hoa_cot(cot_j)
        x_means.append(tb_j)
        x_stds.append(std_j)

        for i in range(n):
            X_norm[i][j] = cot_j_norm[i]

    # Bước 2: Chuẩn hóa cột giá nhà y
    y_norm, y_mean, y_std = chuan_hoa_cot(y_raw)

    # Bước 3: Khởi tạo trọng số w và bias
    weights = [0.0] * so_dac_trung
    bias = 0.0
    lich_su_loss = []

    # Bước 4: Vòng lặp Gradient Descent cập nhật trọng số theo từng hàm Loss
    for epoch in range(epochs):
        y_pred_norm = []
        for i in range(n):
            du_doan = bias
            for j in range(so_dac_trung):
                du_doan += weights[j] * X_norm[i][j]
            y_pred_norm.append(du_doan)

        if loai_loss == "MSE":
            loss_hien_tai = mse_loss(y_norm, y_pred_norm)
            grads_y = mse_derivative(y_norm, y_pred_norm)
        elif loai_loss == "MAE":
            loss_hien_tai = mae_loss(y_norm, y_pred_norm)
            grads_y = mae_derivative(y_norm, y_pred_norm)
        else:
            loss_hien_tai = huber_loss(y_norm, y_pred_norm, delta)
            grads_y = huber_derivative(y_norm, y_pred_norm, delta)

        lich_su_loss.append(loss_hien_tai)

        grad_bias = 0.0
        grad_weights = [0.0] * so_dac_trung
        for i in range(n):
            g_i = grads_y[i]
            grad_bias += g_i
            for j in range(so_dac_trung):
                grad_weights[j] += g_i * X_norm[i][j]

        bias -= lr * grad_bias
        for j in range(so_dac_trung):
            weights[j] -= lr * grad_weights[j]

    # Bước 5: Quy đổi giá dự đoán về đúng đơn vị giá nhà thực tế
    y_pred_thuc = []
    for i in range(n):
        du_doan_norm = bias
        for j in range(so_dac_trung):
            du_doan_norm += weights[j] * X_norm[i][j]
        y_pred_thuc.append(du_doan_norm * y_std + y_mean)

    return {
        "y_pred": y_pred_thuc,
        "loss_history": lich_su_loss,
        "weights": weights,
        "bias": bias,
        "x_means": x_means,
        "x_stds": x_stds,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def du_doan_can_nha_moi(thong_so_moi: list, mo_hinh: dict) -> float:
    """Dự đoán giá cho 1 căn nhà mới từ các thông số nhập vào."""
    du_doan_norm = mo_hinh["bias"]
    for j in range(len(thong_so_moi)):
        x_chuan_hoa = (thong_so_moi[j] - mo_hinh["x_means"][j]) / mo_hinh["x_stds"][j]
        du_doan_norm += mo_hinh["weights"][j] * x_chuan_hoa
    return du_doan_norm * mo_hinh["y_std"] + mo_hinh["y_mean"]


# ==========================================
# GIAO DIỆN CHÍNH STREAMLIT
# ==========================================
st.title("Dự đoán giá nhà theo thông số & Vị trí trung tâm thành phố")
st.caption(
    "Quy ước cột Chi_so_trung_tam (thang 1–5): "
    "1 = Vùng ven | 2 = Ngoại thành | 3 = Vành đai / Cận trung tâm | 4 = Trung tâm hành chính | 5 = Lõi trung tâm"
)

# Thanh bên chỉnh tham số huấn luyện
st.sidebar.header("Cấu hình huấn luyện")
lr = st.sidebar.slider("Tốc độ học (Learning Rate)", 0.005, 0.2, 0.05, step=0.005)
epochs = st.sidebar.slider("Số vòng lặp (Epochs)", 100, 2000, 500, step=100)
delta = st.sidebar.slider("Ngưỡng delta (cho Huber Loss)", 0.1, 5.0, 1.0, step=0.1)

# ==========================================
# BƯỚC 1: CHỌN NGUỒN DỮ LIỆU
# ==========================================
st.subheader("1. Nguồn dữ liệu đầu vào")
che_do_nhap = st.radio(
    "Chọn cách đưa dữ liệu vào:",
    options=[
        "Nhập dãy số theo từng cột từ bàn phím",
        "Gõ trực tiếp trên bảng (kiểu Excel)",
        "Tải file Excel (.xlsx, .xls) hoặc CSV",
    ],
    horizontal=True,
)

ten_cac_cot_x = []
X_list = []
y_true_list = []
ten_cot_y = "Gia_nha_ty"

if che_do_nhap == "Nhập dãy số theo từng cột từ bàn phím":
    so_cot_x = st.number_input(
        "Số lượng cột tham số đầu vào (mặc định 5 cột: Diện tích, Số phòng, Số tầng, Cách trung tâm, Chỉ số trung tâm):",
        min_value=1,
        max_value=8,
        value=5,
        step=1,
    )

    ten_mac_dinh = [
        "Dien_tich_m2",
        "So_phong",
        "So_tang",
        "Cach_trung_tam_km",
        "Chi_so_trung_tam",
        "Mat_tien_m",
    ]
    du_lieu_mac_dinh = [
        "42 48 55 60 68 75 80 88 95 105 115 72",
        "3 3 4 4 5 5 6 6 7 7 8 5",
        "2 2 3 3 3 4 4 4 5 5 5 4",
        "11.0 9.5 8.2 7.0 6.0 5.0 4.2 3.5 2.6 1.8 1.2 5.5",
        "1 2 2 3 3 3 4 4 5 5 5 3",
        "3.5 4.0 4.0 4.2 4.5 4.5 5.0 5.0 5.5 6.0 6.5 4.5",
    ]

    cac_cot_x_tho = []
    khung_cac_cot = st.columns(int(so_cot_x))

    for j in range(int(so_cot_x)):
        with khung_cac_cot[j]:
            ten_def = ten_mac_dinh[j] if j < len(ten_mac_dinh) else f"Tham_so_{j + 1}"
            val_def = du_lieu_mac_dinh[j] if j < len(du_lieu_mac_dinh) else "1 2 3 4 5 6 7 8 9 10 11 12"

            ten_cot = st.text_input(f"Tên cột {j + 1}", value=ten_def, key=f"ten_cot_{j}")
            chuoi_cot = st.text_area(
                f"Giá trị cột {j + 1}",
                value=val_def,
                height=110,
                key=f"gia_tri_cot_{j}",
            )
            ten_cac_cot_x.append(ten_cot.strip() if ten_cot.strip() != "" else f"Cot_{j + 1}")
            cac_cot_x_tho.append(chuoi_cot)

    col_y1, col_y2 = st.columns([1, 3])
    with col_y1:
        ten_cot_y = st.text_input("Tên cột kết quả (Giá nhà)", value="Gia_nha_ty")
    with col_y2:
        chuoi_y = st.text_input(
            "Dãy giá trị Giá nhà thực tế (y_true) — số lượng phần tử phải bằng các cột ở trên:",
            value="3.2 4.1 4.9 5.8 6.6 7.5 8.6 9.5 11.0 12.2 13.5 16.5",
        )

    try:
        y_true_list = tach_chuoi_thanh_so(chuoi_y)
        n = len(y_true_list)

        if n < 3:
            st.warning("Hãy nhập ít nhất 3 giá trị cho mỗi cột để mô hình có thể huấn luyện.")
            st.stop()

        cac_cot_x_so = []
        for j in range(len(cac_cot_x_tho)):
            cot_so = tach_chuoi_thanh_so(cac_cot_x_tho[j])
            if len(cot_so) != n:
                st.error(
                    f"Cột '{ten_cac_cot_x[j]}' đang có {len(cot_so)} số, trong khi cột '{ten_cot_y}' có {n} số. "
                    "Hãy nhập đủ số lượng phần tử bằng nhau cho tất cả các cột."
                )
                st.stop()
            cac_cot_x_so.append(cot_so)

        for i in range(n):
            hang_i = []
            for j in range(len(cac_cot_x_so)):
                hang_i.append(cac_cot_x_so[j][i])
            X_list.append(hang_i)

    except ValueError:
        st.error("Dữ liệu nhập vào có ký tự không phải là số. Chỉ nhập các số thực cách nhau bằng dấu cách hoặc dấu phẩy.")
        st.stop()

elif che_do_nhap == "Gõ trực tiếp trên bảng (kiểu Excel)":
    st.caption("Bấm vào từng ô để sửa số, hoặc bấm dấu '+' ở dòng cuối bảng để thêm căn nhà mới.")
    bang_da_sua = st.data_editor(tao_bang_mau(), num_rows="dynamic", use_container_width=True)
    bang_sach = bang_da_sua.dropna()

    if len(bang_sach) < 3:
        st.warning("Bảng cần có ít nhất 3 dòng dữ liệu đầy đủ để huấn luyện.")
        st.stop()

    tat_ca_cot = list(bang_sach.columns)
    ten_cot_y = st.selectbox("Chọn cột là Giá nhà (y_true):", options=tat_ca_cot, index=len(tat_ca_cot) - 1)
    ten_cac_cot_x = [c for c in tat_ca_cot if c != ten_cot_y]

    X_list = bang_sach[ten_cac_cot_x].astype(float).values.tolist()
    y_true_list = [float(v) for v in bang_sach[ten_cot_y].tolist()]

else:
    col_up, col_dl = st.columns([3, 1])

    with col_up:
        file_tai_len = st.file_uploader(
            "Chọn file dữ liệu từ máy tính (.xlsx, .xls, .csv):",
            type=["xlsx", "xls", "csv"],
        )

    with col_dl:
        st.write("")
        df_mau_dl = tao_bang_mau()
        try:
            bo_dem_excel = io.BytesIO()
            with pd.ExcelWriter(bo_dem_excel, engine="openpyxl") as writer:
                df_mau_dl.to_excel(writer, index=False, sheet_name="Du_lieu_nha")
            st.download_button(
                label="Tải file Excel mẫu (.xlsx)",
                data=bo_dem_excel.getvalue(),
                file_name="du_lieu_gia_nha_mau.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except ImportError:
            st.download_button(
                label="Tải file CSV mẫu (.csv)",
                data=df_mau_dl.to_csv(index=False).encode("utf-8"),
                file_name="du_lieu_gia_nha_mau.csv",
                mime="text/csv",
            )

    if file_tai_len is not None:
        ten_file = file_tai_len.name.lower()
        try:
            if ten_file.endswith((".xlsx", ".xls")):
                excel_file = pd.ExcelFile(file_tai_len)
                danh_sach_sheet = excel_file.sheet_names
                if len(danh_sach_sheet) > 1:
                    sheet_duoc_chon = st.selectbox("File Excel có nhiều sheet, hãy chọn sheet cần dùng:", danh_sach_sheet)
                else:
                    sheet_duoc_chon = danh_sach_sheet[0]
                df_raw = pd.read_excel(excel_file, sheet_name=sheet_duoc_chon)
            else:
                df_raw = pd.read_csv(file_tai_len)
        except ImportError:
            st.error(
                "Máy chưa cài thư viện đọc file Excel (`openpyxl`). "
                "Hãy mở Terminal trong VS Code và chạy lệnh: `pip install openpyxl` rồi tải lại trang."
            )
            st.stop()
        except Exception as err:
            st.error(f"Không thể đọc được file vừa tải lên. Chi tiết lỗi: {err}")
            st.stop()
    else:
        st.info("Chưa tải file lên — hệ thống đang chạy tạm trên **bảng dữ liệu mẫu 12 căn nhà**.")
        df_raw = tao_bang_mau()

    df_so = df_raw.select_dtypes(include=["number"]).dropna()

    if len(df_so.columns) < len(df_raw.columns):
        cac_cot_chu = [c for c in df_raw.columns if c not in df_so.columns]
        st.caption(f"Lưu ý: Đã tự động bỏ qua các cột dạng chữ không dùng để tính toán: {', '.join(map(str, cac_cot_chu))}")

    if df_so.shape[1] < 2 or df_so.shape[0] < 3:
        st.error("File cần có ít nhất 2 cột dạng số (1 cột tham số, 1 cột giá nhà) và tối thiểu 3 dòng dữ liệu hợp lệ.")
        st.stop()

    tat_ca_cot = [str(c) for c in df_so.columns]
    df_so.columns = tat_ca_cot

    col_chon_y, col_chon_x = st.columns([1, 2])
    with col_chon_y:
        ten_cot_y = st.selectbox(
            "1) Chọn cột Giá nhà thực tế (y_true):",
            options=tat_ca_cot,
            index=len(tat_ca_cot) - 1,
        )
    with col_chon_x:
        cot_con_lai = [c for c in tat_ca_cot if c != ten_cot_y]
        ten_cac_cot_x = st.multiselect(
            "2) Chọn các cột tham số đầu vào (X):",
            options=cot_con_lai,
            default=cot_con_lai,
        )

    if len(ten_cac_cot_x) == 0:
        st.warning("Hãy chọn ít nhất 1 cột tham số đầu vào.")
        st.stop()

    with st.expander("Xem trước dữ liệu đọc từ file", expanded=False):
        st.dataframe(df_so[ten_cac_cot_x + [ten_cot_y]], use_container_width=True)

    X_list = df_so[ten_cac_cot_x].astype(float).values.tolist()
    y_true_list = [float(v) for v in df_so[ten_cot_y].tolist()]

# ==========================================
# BƯỚC 2: HUẤN LUYỆN & ĐÁNH GIÁ SAI SỐ
# ==========================================
ket_qua_models = {}
for ten_loss in ["MSE", "MAE", "Huber"]:
    ket_qua_models[ten_loss] = huan_luyen_gia_nha(
        X_list, y_true_list, loai_loss=ten_loss, lr=lr, epochs=epochs, delta=delta
    )

st.subheader("2. Kết quả kiểm tra mức độ sai số theo từng hàm Loss")
gia_trung_binh = sum(y_true_list) / len(y_true_list)

bang_so_sanh = []
for ten_loss in ["MSE", "MAE", "Huber"]:
    y_pred = ket_qua_models[ten_loss]["y_pred"]
    val_mae = mae_loss(y_true_list, y_pred)
    val_rmse = rmse_loss(y_true_list, y_pred)
    val_mse = mse_loss(y_true_list, y_pred)
    val_huber = huber_loss(y_true_list, y_pred, delta)

    try:
        val_r2 = f"{r2_score(y_true_list, y_pred):.4f}"
    except ValueError:
        val_r2 = "N/A"

    phan_tram_lech = (val_mae / abs(gia_trung_binh)) * 100.0 if gia_trung_binh != 0 else 0.0

    bang_so_sanh.append(
        {
            "Hàm Loss huấn luyện": ten_loss,
            "Sai số tuyệt đối TB (MAE)": round(val_mae, 4),
            "Sai số căn bậc 2 (RMSE)": round(val_rmse, 4),
            "Sai số bình phương (MSE)": round(val_mse, 4),
            f"Huber Loss (d={delta})": round(val_huber, 4),
            "Độ phù hợp (R² Score)": val_r2,
            "Mức lệch TB so với giá thực (%)": f"{phan_tram_lech:.2f}%",
        }
    )

st.dataframe(pd.DataFrame(bang_so_sanh), use_container_width=True, hide_index=True)

# ==========================================
# BƯỚC 3: ĐỒ THỊ & BẢNG CHI TIẾT TỪNG CĂN
# ==========================================
st.subheader("3. Biểu đồ & Chi tiết từng dòng dữ liệu")
col1, col2 = st.columns(2)
mau_sac = {"MSE": "#EF553B", "MAE": "#00CC96", "Huber": "#636EFA"}

with col1:
    fig_scatter = go.Figure()
    for ten_loss in ["MSE", "MAE", "Huber"]:
        fig_scatter.add_trace(
            go.Scatter(
                x=y_true_list,
                y=ket_qua_models[ten_loss]["y_pred"],
                mode="markers",
                name=f"Dự đoán ({ten_loss})",
                marker=dict(size=9, color=mau_sac[ten_loss]),
            )
        )
    min_v, max_v = min(y_true_list), max(y_true_list)
    fig_scatter.add_trace(
        go.Scatter(
            x=[min_v, max_v],
            y=[min_v, max_v],
            mode="lines",
            name="Đường chuẩn (y = y_pred)",
            line=dict(color="gray", dash="dash"),
        )
    )
    fig_scatter.update_layout(
        title="Giá thực tế vs Giá dự đoán (càng sát đường đứt càng ít sai số)",
        xaxis_title=f"{ten_cot_y} (Thực tế)",
        yaxis_title=f"{ten_cot_y} (Dự đoán)",
        height=400,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col2:
    fig_bar = go.Figure()
    nhan_mau = [f"Mẫu {i + 1}" for i in range(len(y_true_list))]
    fig_bar.add_trace(go.Bar(x=nhan_mau, y=y_true_list, name="Giá thực tế", marker_color="#2E4053"))
    for ten_loss in ["MSE", "MAE", "Huber"]:
        fig_bar.add_trace(
            go.Bar(
                x=nhan_mau,
                y=ket_qua_models[ten_loss]["y_pred"],
                name=f"Dự đoán ({ten_loss})",
                marker_color=mau_sac[ten_loss],
            )
        )
    fig_bar.update_layout(
        title="Đối chiếu từng căn nhà trong dữ liệu",
        barmode="group",
        xaxis_title="Thứ tự mẫu",
        yaxis_title=ten_cot_y,
        height=400,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Bảng đối chiếu từng dòng và dự đoán căn nhà mới
tab_chi_tiet, tab_du_doan = st.tabs(["Bảng sai số từng dòng", "Thử dự đoán căn nhà mới"])

with tab_chi_tiet:
    bang_chi_tiet = {}
    for j in range(len(ten_cac_cot_x)):
        cot_j = []
        for i in range(len(X_list)):
            cot_j.append(X_list[i][j])
        bang_chi_tiet[ten_cac_cot_x[j]] = cot_j

    bang_chi_tiet[f"{ten_cot_y}_thực_tế"] = y_true_list
    for ten_loss in ["MSE", "MAE", "Huber"]:
        preds = ket_qua_models[ten_loss]["y_pred"]
        bang_chi_tiet[f"Dự_đoán_{ten_loss}"] = [round(p, 3) for p in preds]
        bang_chi_tiet[f"Lệch_{ten_loss}"] = [round(abs(y_true_list[i] - preds[i]), 3) for i in range(len(y_true_list))]

    st.dataframe(pd.DataFrame(bang_chi_tiet), use_container_width=True)

with tab_du_doan:
    st.write("Nhập thông số và chọn vị trí trung tâm của 1 căn nhà mới để xem 3 mô hình dự đoán giá:")
    cac_o_nhap = st.columns(len(ten_cac_cot_x))
    thong_so_moi = []

    khu_vuc_map = {
        "1 - Vùng ven đô thị": 1.0,
        "2 - Ngoại thành mở rộng": 2.0,
        "3 - Vành đai / Cận trung tâm": 3.0,
        "4 - Trung tâm hành chính": 4.0,
        "5 - Lõi trung tâm thành phố": 5.0,
    }

    for j in range(len(ten_cac_cot_x)):
        ten_cot_hien_tai = ten_cac_cot_x[j]
        cot_j = [X_list[i][j] for i in range(len(X_list))]
        gia_tri_tb = round(sum(cot_j) / len(cot_j), 2)

        with cac_o_nhap[j]:
            if ten_cot_hien_tai == "Chi_so_trung_tam":
                lua_chon = st.selectbox(
                    "Vị trí trung tâm (1–5)",
                    options=list(khu_vuc_map.keys()),
                    index=2,
                    key=f"moi_{j}",
                )
                thong_so_moi.append(khu_vuc_map[lua_chon])
            else:
                val = st.number_input(f"{ten_cot_hien_tai}", value=gia_tri_tb, key=f"moi_{j}")
                thong_so_moi.append(val)

    c1, c2, c3 = st.columns(3)
    c1.metric("Dự đoán theo MSE", f"{du_doan_can_nha_moi(thong_so_moi, ket_qua_models['MSE']):.3f}")
    c2.metric("Dự đoán theo MAE", f"{du_doan_can_nha_moi(thong_so_moi, ket_qua_models['MAE']):.3f}")
    c3.metric("Dự đoán theo Huber", f"{du_doan_can_nha_moi(thong_so_moi, ket_qua_models['Huber']):.3f}")