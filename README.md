# Vận dụng khung Cyber Resilience Cube trong phòng vệ Web API chống tấn công DDoS

Đề tài: `DT016`
Học phần: An toàn hệ thống thông tin
Giảng viên hướng dẫn: ThS. Phạm Trọng Huynh
Sinh viên: Ngô Quang Chương
MSSV: `1150080087`
Lớp: `11-ĐH-THMT`

## Giới thiệu

Mã nguồn này gồm hai giai đoạn thực nghiệm đánh giá khả năng chống chịu DDoS tầng ứng dụng của Web API theo khung Cyber Resilience Cube.

Giai đoạn 2 so sánh bốn mô hình cơ sở gồm `Random Forest`, `Decision Tree`, `Naive Bayes` và `Logistic Regression`. Ngưỡng `tau*` được khóa trên `Val_2017`, sau đó `Random Forest` được đánh giá qua ba seed `11`, `22` và `33` trên `CSE-CIC-IDS2018` và `CIC-DDoS2019` với bước khử trùng lặp SHA-256 chéo.

Giai đoạn 3 dựng testbed HTTP cục bộ bằng `FastAPI`, `Uvicorn` và `aiohttp` để so sánh ba chế độ phòng vệ `No Defense`, `Static Rate-Limit` và `Random Forest + Cube 4-Phase` trên cùng ba seed `11`, `22` và `33`.

## Cấu trúc thư mục

| Đường dẫn | Mô tả |
| --- | --- |
| `src/resilience_cube/` | Mã nguồn lõi gồm `data_loader.py`, `rf_detector.py` và `live_api_testbed.py` |
| `scripts/run_stage2_model.py` | Chạy thực nghiệm Giai đoạn 2 |
| `scripts/run_stage3_live_api.py` | Chạy thực nghiệm Giai đoạn 3 |
| `scripts/verify_stage2.py` | Kiểm tra kết quả Giai đoạn 2 |
| `scripts/verify_stage3.py` | Kiểm tra kết quả Giai đoạn 3 |
| `outputs/` | Kết quả thực nghiệm dạng CSV, JSON và `manifest.json` |
| `outputs/models/` | Ba mô hình Random Forest đã lưu định dạng `.joblib` |
| `reports/figures/` | Biểu đồ và hình ảnh minh họa |
| `data_raw/` | Thư mục chứa 6 tệp CSV dữ liệu |
| `requirements.txt` | Danh sách thư viện Python |

## Cài đặt

Dự án dùng Python 3.12, đã chạy trên bản `3.12.0`. Cài thư viện bằng lệnh:

```bash
pip install -r requirements.txt
```

Phiên bản các thư viện chính trong `requirements.txt`:

- `numpy==2.4.3`, `pandas==3.0.3`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`
- `fastapi==0.166.0`, `uvicorn==0.54.0`, `aiohttp==3.13.3`

## Kiểm tra kết quả có sẵn

Nếu chỉ kiểm tra lại kết quả đã lưu trong `outputs/`, chạy hai lệnh sau mà không cần tải dữ liệu gốc:

```bash
python scripts/verify_stage2.py
python scripts/verify_stage3.py
```

`verify_stage2.py` kiểm tra đủ 73 đặc trưng sạch, 0% trùng lặp SHA-256 chéo, đủ 4 mô hình cơ sở, kết quả sau `Adapt` ở Wave 2 và `FPR <= 5%`. `verify_stage3.py` kiểm tra đủ 3 seed × 3 chế độ, mỗi lượt trên 500 request hợp lệ và mức cải thiện của `Random Forest + Cube 4-Phase` trên `Q_min`, `R_tot`, `P95` và `FPR`.

## Dữ liệu và chạy lại từ đầu

Tải ba bộ dữ liệu công khai từ Canadian Institute for Cybersecurity của University of New Brunswick:

- CIC-IDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
- CSE-CIC-IDS2018: https://www.unb.ca/cic/datasets/ids-2018.html
- CIC-DDoS2019: https://www.unb.ca/cic/datasets/ddos-2019.html

Đặt 6 tệp CSV vào `data_raw/`:

| Tên tệp | Dung lượng |
| --- | ---: |
| `CIC_IDS2017_Wednesday_DoS.csv` | 214.7 MB |
| `CIC_IDS2017_Friday_DDoS.csv` | 73.6 MB |
| `CSE_CIC_IDS2018_Thursday_DoS.csv` | 358.5 MB |
| `CSE_CIC_IDS2018_Friday_DoS.csv` | 318.3 MB |
| `CIC_DDoS2019_0112_UDPLag.csv` | 150.7 MB |
| `CIC_DDoS2019_Portmap.csv` | 75.0 MB |

Từ thư mục gốc của repo, chạy:

```bash
python scripts/run_stage2_model.py
python scripts/run_stage3_live_api.py
```

Giai đoạn 2 cố định seed `11`, `22` và `33` nên kết quả CSV và JSON ổn định giữa các lần chạy. Giai đoạn 3 tạo tải HTTP cục bộ nên `P95`, `Mean_ms`, `MTTD` và `Q_min` có thể lệch nhẹ tùy CPU và hệ điều hành.

## Mô hình trong `outputs/models/`

- `rf_2017_base_seed11.joblib`: mô hình Random Forest huấn luyện trên `CIC-IDS2017`, kèm `tau_star` và `feature_names`.
- `rf_adapted_ids2018_seed11.joblib`: mô hình sau bước `Adapt` cho `CSE-CIC-IDS2018`.
- `rf_adapted_ddos2019_seed11.joblib`: mô hình sau bước `Adapt` cho `CIC-DDoS2019`.
