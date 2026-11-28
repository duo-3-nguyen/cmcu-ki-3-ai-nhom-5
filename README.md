# Phân loại ảnh thời tiết bằng KNN và SVM (Weather Image Classification)

Bài tập lớn môn Trí tuệ nhân tạo — Nhóm 5: xây dựng quy trình làm sạch dữ liệu, trích xuất đặc trưng thủ công, huấn luyện và đánh giá mô hình **KNN** và **SVM (`balanced`)** cho bài toán phân loại ảnh thời tiết 5 lớp.

## 1. Dataset

* **Nguồn (Hugging Face)**: `prithivMLmods/WeatherNet-05-18039` (**18.039 ảnh gốc**, sau khi làm sạch còn **17.735 ảnh**).
* **5 lớp thời tiết**: `cloudy/overcast`, `foggy/hazy`, `rain/storm`, `snow/frosty`, `sun/clear`.

## 2. Giới thiệu các file và thư mục trong repository

| File / Thư mục | Mô tả |
| :--- | :--- |
| [weather_classification_knn_svm.ipynb](weather_classification_knn_svm.ipynb) | Notebook chính (20 cells) thực hiện toàn bộ pipeline: nạp và khảo sát 18.039 ảnh gốc; làm sạch dữ liệu theo 4 luật; chia phân tầng Train/Val/Test (70/15/15, `random_seed = 0`); trích xuất đặc trưng theo 3 bước (Baseline pixel thô RGB `16×16` → Histogram HSV 3 dải ngang → Bổ sung Sobel và độ sáng khác màu trắng); tinh chỉnh tham số `k` (KNN) và `C` (SVM `balanced`) trên Validation; phân tích lỗi và đánh giá trên Test. |
| [visualize_feature_extraction.ipynb](visualize_feature_extraction.ipynb) | Notebook minh họa trực quan (13 cells) các bước trích xuất đặc trưng trên ảnh mẫu: thu nhỏ ảnh về `16×16` lấy vector RGB (768 chiều), chia ảnh gốc thành 3 dải ngang (Trên — Giữa — Dưới), tách kênh `H, S, V` và vẽ histogram màu, tính đặc trưng cạnh Sobel (6 chiều) và độ sáng khác màu trắng (9 chiều). |
| [bao_cao_bai_tap_lon.md](bao_cao_bai_tap_lon.md) | Báo cáo bài tập lớn đầy đủ (Markdown): bảng phân công nhiệm vụ, tổng quan đề tài, lý do chọn KNN/SVM, sơ đồ tổng thể, phân tích thuật toán & tham số, kết quả thực nghiệm, biểu đồ minh họa và đánh giá kết quả. |
| [Mẫu báo cáo bài tập lớn - Trí tuệ nhân tạo.docx](Mẫu%20báo%20cáo%20bài%20tập%20lớn%20-%20Trí%20tuệ%20nhân%20tạo.docx) | Biểu mẫu Word quy định cấu trúc trình bày báo cáo bài tập lớn môn Trí tuệ nhân tạo. |
| [Tiêu chí đánh giá của giáo viên.md](Tiêu%20chí%20đánh%20giá%20của%20giáo%20viên.md) | Bảng tiêu chí và thang điểm đánh giá bài tập lớn của giảng viên (tổng 10 điểm). |
| [cleaning_log.csv](cleaning_log.csv) | Nhật ký làm sạch dữ liệu gồm **327 dòng** (`image_id`, `original_label`, `rule`, `action`, `detail`), ghi nhận 4 luật xử lý: `1_anh_trang_den` (DROP: 229), `2_xoa_vien_den_trang` (CROP_BORDER: 23), `3_ty_le_cuc_doan` (DROP: 34) và `4_trung_khac_nhan` (DROP: 41). |
| [kaggle_jupyter.py](kaggle_jupyter.py) | Công cụ CLI Python thuần (REST + WebSocket, không phụ thuộc thư viện ngoài) để kiểm tra kernel và chạy script `.py` hoặc notebook `.ipynb` từ máy local lên Kaggle Jupyter Server, đồng thời lưu ảnh biểu đồ về `outputs/`. |
| [outputs/weather_classification_knn_svm/](outputs/weather_classification_knn_svm/) | 9 ảnh biểu đồ kết quả xuất ra từ `weather_classification_knn_svm.ipynb` (được nhúng trực tiếp trong `bao_cao_bai_tap_lon.md`). |
| [outputs/visualize_feature_extraction/](outputs/visualize_feature_extraction/) | 16 ảnh minh họa trực quan xuất ra từ `visualize_feature_extraction.ipynb`. |
| [.gitignore](.gitignore) | Quy tắc loại trừ khỏi Git: cache Python (`__pycache__/`), `.ipynb_checkpoints/`, file chứa URL/token và kernel ID của Kaggle (`Kaggle's Jupyter Server - VSCode Compatible URL.txt`, `kaggle_url.txt`, `.kaggle_kernel_id.txt`), các thư mục thử nghiệm nháp trong `outputs/*` và file tạm của hệ điều hành/Office. |

### Các file cục bộ không theo dõi trên Git (đã cấu hình trong `.gitignore`)

* `Kaggle's Jupyter Server - VSCode Compatible URL.txt` (hoặc `kaggle_url.txt` dự phòng): Lưu đường dẫn kèm token kết nối tới Kaggle Jupyter Server.
* `.kaggle_kernel_id.txt`: Lưu ID của kernel Kaggle đang hoạt động, do `kaggle_jupyter.py` tự động tạo/cập nhật.
* `outputs/<thu_muc_nhap>/`: Các thư mục ảnh chạy thử nghiệm/nháp (`draft_*`, `pilot_*`, `test_*`, `bench_*`, `inspect_*`, `time_*`).

## 3. Cách chạy qua Kaggle Jupyter Server

1. Mở Kaggle Notebook → **Run** → lấy link **Jupyter Server - VSCode Compatible URL** và dán vào file `Kaggle's Jupyter Server - VSCode Compatible URL.txt` ở thư mục gốc của repo.
2. Dùng [kaggle_jupyter.py](kaggle_jupyter.py) để kiểm tra và chạy code từ máy local lên Kaggle:

```powershell
# Kiểm tra server và kernel đang chạy
python kaggle_jupyter.py status

# Chạy nhanh một đoạn code Python trên Kaggle kernel
python kaggle_jupyter.py exec "import os; print(os.listdir('/kaggle/working'))"

# Chạy một file script .py (tự lưu ảnh matplotlib vào outputs/<tên_file> hoặc thư mục chỉ định)
python kaggle_jupyter.py run_py your_script.py [output_img_dir]

# Chạy toàn bộ hoặc từng cell của notebook .ipynb (và lưu output trực tiếp vào file)
python kaggle_jupyter.py run_nb weather_classification_knn_svm.ipynb [cell_0,cell_1,...]
```
