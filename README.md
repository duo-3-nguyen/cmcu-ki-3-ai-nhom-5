# Phân loại ảnh thời tiết bằng KNN và SVM

Bài tập lớn môn Trí tuệ nhân tạo — Nhóm 5: làm sạch dữ liệu, trích xuất feature, huấn luyện và đánh giá hai mô hình **KNN** và **SVM (`balanced`)** cho bài toán phân loại ảnh thời tiết 5 lớp.

## 1. Dataset

* **Nguồn (Hugging Face)**: `prithivMLmods/WeatherNet-05-18039` (**18.039 ảnh gốc**, sau 4 bước làm sạch còn **17.735 ảnh**).
* **5 lớp thời tiết**: `cloudy or overcast`, `foggy or hazy`, `rain or strom`, `snow or frosty`, `sun or clear`.

## 2. Cấu trúc thư mục

```text
.
├── README.md
├── .gitignore
├── docs/                                         # Tài liệu & mẫu báo cáo của giảng viên
│   ├── Mẫu báo cáo bài tập lớn - Trí tuệ nhân tạo.docx
│   └── Tiêu chí đánh giá của giáo viên.md
├── notebooks/                                    # Code thực nghiệm và minh họa
│   ├── weather_classification_knn_svm.ipynb      # Notebook chính (34 cells)
│   └── visualize_feature_extraction.ipynb        # Notebook minh họa cách trích xuất feature
├── report/                                       # Báo cáo bài tập lớn của nhóm
│   └── bao_cao_bai_tap_lon.md
├── outputs/                                      # Kết quả xuất ra từ notebook
│   ├── cleaning_log.csv                          # Cleaning log 4 bước làm sạch (342 dòng)
│   ├── weather_classification_knn_svm/           # 10 ảnh biểu đồ, confusion matrix & ảnh đoán sai
│   └── visualize_feature_extraction/             # 6 ảnh minh họa trích xuất feature
└── scripts/                                      # Công cụ hỗ trợ chạy code từ xa
    └── kaggle_jupyter.py
```

### Mô tả nhanh các file chính

| File / Thư mục | Mô tả |
| :--- | :--- |
| [notebooks/weather_classification_knn_svm.ipynb](notebooks/weather_classification_knn_svm.ipynb) | Notebook chính (34 cells): load và làm sạch dữ liệu theo 4 bước; chia `stratify` Train/Val/Test (70/15/15, `random_seed = 0`); chạy baseline pixel thô `16×16` RGB (768 feature) và Histogram HSV 3 dải ngang + Sobel Mean (78 feature); dò `k` và `C` trên Val; đánh giá trên Test kèm confusion matrix và 12 ảnh đoán sai cho từng mô hình. |
| [notebooks/visualize_feature_extraction.ipynb](notebooks/visualize_feature_extraction.ipynb) | Notebook minh họa trực quan (11 cells) các bước trích xuất feature trên 1 ảnh mẫu (`#12452`, `sun/clear` có 3 dải ngang rõ ràng): resize `16×16` RGB, chia 3 dải ngang, tách kênh `H/S/V` (kênh `S` và `V` trắng đen) kèm histogram 8 bins và cạnh Sobel. |
| [report/bao_cao_bai_tap_lon.md](report/bao_cao_bai_tap_lon.md) | Báo cáo bài tập lớn (Markdown), nhúng trực tiếp các biểu đồ trong `outputs/weather_classification_knn_svm/`. |
| [outputs/cleaning_log.csv](outputs/cleaning_log.csv) | Cleaning log gồm **342 dòng** (`image_id`, `original_label`, `rule`, `action`, `detail`): `1_anh_trang_den` (229), `2_cat_vien_cung_mau` (38), `3_ty_le_cuc_doan` (34), `4_trung_khac_nhan` (41). |
| [outputs/weather_classification_knn_svm/](outputs/weather_classification_knn_svm/) | 10 ảnh kết quả xuất từ notebook chính (phân bố lớp, minh họa làm sạch, biểu đồ dò `k`/`C`, F1 từng lớp, confusion matrix và 12 ảnh đoán sai). |
| [outputs/visualize_feature_extraction/](outputs/visualize_feature_extraction/) | 6 ảnh minh họa xuất từ notebook trực quan hóa feature. |
| [docs/](docs/) | [Biểu mẫu Word của trường](docs/Mẫu%20báo%20cáo%20bài%20tập%20lớn%20-%20Trí%20tuệ%20nhân%20tạo.docx) và [tiêu chí chấm điểm của giảng viên](docs/Tiêu%20chí%20đánh%20giá%20của%20giáo%20viên.md). |
| [scripts/kaggle_jupyter.py](scripts/kaggle_jupyter.py) | Script CLI Python thuần (REST + WebSocket) để chạy `.py` hoặc `.ipynb` từ máy local lên Kaggle Jupyter Server và tự lưu ảnh biểu đồ vào `outputs/`. |

### Các file cục bộ không đưa lên Git (trong `.gitignore`)

* `Kaggle's Jupyter Server - VSCode Compatible URL.txt` (hoặc `kaggle_url.txt`): đặt ở thư mục gốc repo, chứa link kèm token kết nối Kaggle Jupyter Server.
* `.kaggle_kernel_id.txt`: lưu ID kernel Kaggle đang chạy, do `scripts/kaggle_jupyter.py` tự tạo.
* Các thư mục thử nghiệm/nháp khác trong `outputs/*`.

## 3. Cách chạy qua Kaggle Jupyter Server

1. Mở Kaggle Notebook → **Run** → lấy link **Jupyter Server - VSCode Compatible URL** và dán vào file `Kaggle's Jupyter Server - VSCode Compatible URL.txt` ở thư mục gốc repo.
2. Chạy lệnh bằng [scripts/kaggle_jupyter.py](scripts/kaggle_jupyter.py):

```powershell
# Kiểm tra server và kernel đang chạy
python scripts/kaggle_jupyter.py status

# Chạy nhanh một đoạn Python trên Kaggle kernel
python scripts/kaggle_jupyter.py exec "import os; print(os.listdir('/kaggle/working'))"

# Chạy một file script .py (tự lưu ảnh matplotlib vào outputs/<tên_file>)
python scripts/kaggle_jupyter.py run_py your_script.py [output_img_dir]

# Chạy toàn bộ hoặc từng cell của notebook (lưu output trực tiếp vào file)
python scripts/kaggle_jupyter.py run_nb notebooks/weather_classification_knn_svm.ipynb [cell_0,cell_1,...]
```
