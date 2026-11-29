# BÁO CÁO BÀI TẬP LỚN: PHÂN LOẠI ẢNH THỜI TIẾT BẰNG KNN VÀ SVM

---

# BẢNG PHÂN CÔNG NHIỆM VỤ

| STT | Thành viên | Mã sinh viên | Nhiệm vụ chính |
| :---: | :--- | :--- | :--- |
| 1 | Nguyễn Quý Dương |  |  |
| 2 | Trần Tuấn Dũng |  |  |
| 3 | Phạm Văn Quang |  |  |
| 4 | Đoàn Trần Gia Phong |  |  |

---

# 1. TỔNG QUAN ĐỀ TÀI VÀ ĐỀ XUẤT GIẢI PHÁP

## 1.1. Bài toán và ứng dụng
Đề tài thực hiện bài toán **phân loại ảnh thời tiết** ngoài trời vào 5 lớp khác nhau. Bài toán này có thể dùng trong một số tình huống thực tế như:
- Hỗ trợ cảnh báo thời tiết xấu (mưa lớn, sương mù dày, tuyết rơi) từ camera giao thông hoặc camera hành trình.
- Tự động phân loại và gắn nhãn ảnh chụp ngoài trời theo thời tiết.
- Theo dõi tình trạng trời nắng hay nhiều mây tại khu vực đặt camera.

## 1.2. Dữ liệu sử dụng
Dataset sử dụng là **`prithivMLmods/WeatherNet-05-18039`** trên Hugging Face gồm **18.039 ảnh**, chia thành **5 lớp** (giữ nguyên tên gốc từ dataset):
1. `cloudy or overcast` (nhiều mây / âm u): **6.702 ảnh** (37,15%)
2. `foggy or hazy` (sương mù): **1.261 ảnh** (6,99%)
3. `rain or strom` (mưa / bão): **1.927 ảnh** (10,68%)
4. `snow or frosty` (tuyết / băng giá): **1.875 ảnh** (10,39%)
5. `sun or clear` (nắng / trời quang): **6.274 ảnh** (34,78%)

Dữ liệu có hai điểm cần lưu ý:
- **Mất cân bằng dữ liệu (imbalanced)**: hai lớp `cloudy or overcast` và `sun or clear` chiếm gần 72% tổng số ảnh, trong khi `foggy or hazy` chỉ khoảng 7%. Do đó ngoài *Accuracy*, cần dùng thêm **Macro-F1** để đánh giá công bằng cho các lớp ít ảnh.
- **Có ảnh nhiễu từ Internet**: lẫn ảnh trắng đen, ảnh có viền cùng màu xung quanh, ảnh quá dài hoặc quá hẹp và một số ảnh trùng nhau nhưng bị gắn nhãn khác nhau, nên cần làm sạch trước khi train.

## 1.3. Các chức năng chính của chương trình
Chương trình trong notebook [weather_classification_knn_svm.ipynb](../notebooks/weather_classification_knn_svm.ipynb) gồm **6 bước**:
1. **Load và làm sạch dữ liệu**: đọc 18.039 ảnh gốc, thực hiện 4 bước làm sạch (xóa ảnh trắng đen, cắt viền cùng màu, xóa ảnh quá dài/hẹp, xóa bản sai nhãn ở ảnh trùng khác nhãn) và lưu cleaning log vào [cleaning_log.csv](../outputs/cleaning_log.csv), giữ lại **17.735 ảnh sạch**.
2. **Chia tập dữ liệu**: chia theo tỷ lệ **70% Train (12.414 ảnh) / 15% Val (2.660 ảnh) / 15% Test (2.661 ảnh)** (`stratify`, giữ nguyên tỷ lệ các lớp, `random_seed = 0`).
3. **Chạy thử KNN và SVM với pixel thô**: resize ảnh về `16×16` RGB (768 feature), chuẩn hóa và chạy thử trên tập Val với `k = 5`, `C = 0.1` làm baseline; xem confusion matrix và 12 ảnh đoán sai của từng mô hình.
4. **Chạy thử KNN và SVM với Histogram HSV + Sobel**: chia ảnh thành 3 dải ngang, tính Histogram HSV + trung bình cạnh Sobel (78 feature), chạy trên tập Val với cùng `k = 5`, `C = 0.1` để so sánh trực tiếp với pixel thô.
5. **Dò `k` và `C` trên tập Val**: dò `k` (KNN) và `C` (SVM balanced) trên bộ Histogram HSV + Sobel để chọn tham số có Macro-F1 cao nhất.
6. **Đánh giá trên tập Test**: kiểm tra trên tập Test bằng `k` và `C` vừa tìm được; xem bảng điểm từng lớp, confusion matrix và 12 ảnh đoán sai của từng mô hình.

## 1.4. Các phương pháp có thể áp dụng và lý do chọn KNN, SVM
Sau khi chuyển ảnh thành vector số, có thể áp dụng một số thuật toán Machine Learning cơ bản như sau:

| Thuật toán | Ưu điểm | Nhược điểm |
| :--- | :--- | :--- |
| **Naive Bayes** | Chạy rất nhanh, ít tham số | Giả định các feature độc lập nhau, không đúng với màu sắc và cạnh trong ảnh |
| **Decision Tree** | Dễ hiểu cách phân chia, không cần chuẩn hóa | Dễ overfitting khi số chiều lớn |
| **Random Forest** | Ổn định, ít overfitting hơn Decision Tree | Mô hình lớn, có nhiều tham số cần chỉnh |
| **KNN** | Dễ hiểu, gần như không tốn thời gian train, không cần dữ liệu phân tách tuyến tính | Kém hiệu quả khi số chiều lớn, nhạy với thang đo; tập train càng lớn thì dự đoán càng chậm |
| **SVM** | Tìm ranh giới phân tách tốt, dự đoán rất nhanh | Hiệu quả giảm nếu dữ liệu khó phân tách tuyến tính |

**Lý do lựa chọn**: Nhóm chọn **KNN** và **SVM** vì đây là hai thuật toán cơ bản, phù hợp với chương trình học.

---

# 2. PHƯƠNG PHÁP THỰC HIỆN

## 2.1. Sơ đồ tổng thể

```mermaid
flowchart TD
    A["1. Load 18.039 ảnh gốc & Làm sạch (4 bước)<br/>(Lưu cleaning_log.csv, còn 17.735 ảnh sạch)"] --> B["2. Chia dữ liệu (stratify, random_seed = 0)<br/>70% Train (12.414) / 15% Val (2.660) / 15% Test (2.661)"]
    B --> C1["3. Pixel thô 16×16 RGB (768 feature)<br/>Chạy KNN (k=5) & SVM (C=0.1) trên Val<br/>+ Confusion matrix & 12 ảnh đoán sai"]
    B --> C2["4. Histogram HSV 3 dải + Sobel Mean (78 feature)<br/>Chạy KNN (k=5) & SVM (C=0.1) trên Val"]
    C1 --> D["So sánh trên Val → Chọn Histogram HSV + Sobel"]
    C2 --> D
    D --> E["5. Dò k (KNN) & C (SVM balanced) trên Val"]
    E --> F["6. Đánh giá trên tập Test (2.661 ảnh)<br/>với k và C tốt nhất<br/>+ Confusion matrix & 12 ảnh đoán sai"]
```

## 2.2. Hai thuật toán sử dụng

1. **K-Nearest Neighbors (KNN)**:
   - **Cách hoạt động**: Khi gặp ảnh mới, KNN tính khoảng cách từ vector của ảnh đó tới toàn bộ ảnh trong tập Train, lấy ra **`k` ảnh gần nhất** để chọn nhãn. Nhóm dùng `weights = "distance"` để ảnh càng gần có trọng số càng lớn.
   - **Tham số chính**: Số láng giềng `k` (dò trên `{3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25}`). Nếu `k` quá nhỏ thì dễ bị ảnh nhiễu (outlier) làm lệch kết quả; nếu `k` quá lớn thì lớp ít ảnh dễ bị lớp nhiều ảnh lấn át.

2. **Support Vector Machine — SVM (balanced)**:
   - **Cách hoạt động**: Tìm các mặt phẳng phân tách (hyperplane) giữa 5 lớp sao cho margin rộng nhất có thể.
   - **Tham số chính**:
     - Tham số **`C` (regularization)** (dò trên `{0.001, 0.01, 0.1, 1}`): `C` nhỏ ưu tiên margin rộng để tránh overfitting; `C` lớn ép mô hình phân loại đúng nhiều hơn trên tập Train.
     - Tham số **`class_weight = "balanced"`**: tăng trọng số cho các lớp ít ảnh như `foggy or hazy`, `rain or strom`, `snow or frosty` để mô hình không bỏ qua chúng.

## 2.3. Hai cách trích xuất đặc trưng

1. **Pixel thô `16×16` RGB (768 feature — baseline)**:
   - Resize mỗi ảnh về `16×16`, chia giá trị pixel cho 255 rồi flatten thành vector `16 × 16 × 3 = 768` số.
   - Ưu điểm là đơn giản nhất; nhược điểm là số chiều lớn và dễ sai khi vị trí vật thể (nhà cửa, cây cối...) trong ảnh thay đổi.

2. **Histogram HSV + Sobel theo 3 dải ngang (78 feature)**:
   - Ảnh thời tiết ngoài trời thường có bố cục chia khá rõ theo chiều dọc: **dải trên** là bầu trời, **dải giữa** là cảnh vật, **dải dưới** là mặt đường, mặt đất hoặc tuyết. Vì vậy ảnh được chia theo chiều cao thành **3 dải ngang bằng nhau**.
   - **Histogram HSV (72 feature)**: Chuyển ảnh từ `RGB` sang **`HSV`** (tông màu `H`, độ đậm màu `S`, độ sáng `V`). Trên mỗi dải tính histogram **8 bins** cho từng kênh rồi chia cho số pixel trong dải → `3 × 3 × 8 = 72` giá trị.
   - **Sobel (6 feature)**: Chuyển ảnh sang ảnh xám, tính cạnh ngang `|Sobel_x|` và cạnh dọc `|Sobel_y|` (`ksize = 3`), rồi lấy trung bình (`mean`) trên từng dải → `3 × 2 = 6` giá trị. Phần này phản ánh độ sắc nét của cảnh, giúp tách ảnh mờ sương (`foggy or hazy`) khỏi trời nhiều mây (`cloudy or overcast`).

## 2.4. Chuẩn hóa và công cụ thực hiện
- **Chuẩn hóa**: Dùng `StandardScaler` (`fit` trên tập Train, `transform` trên Val và Test) để đưa phần Histogram (nằm trong `[0, 1]`) và phần Sobel (giá trị lớn hơn) về cùng thang đo, tránh việc Sobel lấn át khi KNN tính khoảng cách.
- **Công cụ**: Python 3 trên Jupyter Notebook với các thư viện `datasets`, `opencv-python (cv2)`, `numpy`, `pandas`, `scikit-learn` và `matplotlib`.

---

# 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

## 3.1. Load và làm sạch dữ liệu

Dataset gốc gồm **18.039 ảnh**. Chương trình quét toàn bộ ảnh theo **4 bước làm sạch** và lưu cleaning log vào [cleaning_log.csv](../outputs/cleaning_log.csv):

1. **Xóa ảnh trắng đen (`1_anh_trang_den` — 229 ảnh)**: Với mỗi pixel, tính hiệu giữa kênh lớn nhất và nhỏ nhất (`max - min`); nếu 99% pixel có hiệu `<= 2` thì xóa (ví dụ `#10783`). Cách này lọc đúng ảnh trắng đen mà không xóa nhầm ảnh sương mù hay tuyết thật.
2. **Cắt viền cùng màu (`2_cat_vien_cung_mau` — 38 ảnh)**: Quét từ 4 mép ảnh vào trong để tìm các hàng/cột cùng màu (`std < 3,5`). Chỉ cắt khi có **viền cùng màu ở cả hai cạnh đối diện** (trên–dưới hoặc trái–phải) chiếm từ `1,5%` diện tích trở lên (ví dụ `#6000` cắt từ `480×360` còn `480×320`, `#9302` cắt từ `374×500` còn `308×449`). Điều kiện hai cạnh đối diện cùng màu giúp giữ nguyên bầu trời tự nhiên và ảnh chụp qua khung cửa sổ như `#7617`.
3. **Xóa ảnh quá dài hoặc quá hẹp (`3_ty_le_cuc_doan` — 34 ảnh)**: Xóa ảnh có tỷ lệ cạnh `max(W, H) / min(W, H) > 2,5` (ví dụ `#10735` kích thước `500×118`, tỷ lệ `4,24x`).
4. **Xóa ảnh trùng nhưng khác nhãn (`4_trung_khac_nhan` — 41 ảnh từ 38 nhóm)**: Resize ảnh về `9×8` để gom nhanh các ảnh giống nhau rồi kiểm tra lại bằng `MAE < 8` trên ảnh `64×64`. Với 38 nhóm trùng nhưng khác nhãn, giữ lại 1 ảnh đúng nhãn (đã kiểm tra bằng mắt) và xóa bản sai nhãn (ví dụ giữ `#0` là `cloudy or overcast`, xóa `#7146` gắn nhầm `foggy or hazy`).

**Tổng hợp từ [cleaning_log.csv](../outputs/cleaning_log.csv) (342 dòng):**

| Bước làm sạch (`rule`) | Hành động (`action`) | Số ảnh | Ví dụ |
| :--- | :---: | :---: | :--- |
| `1_anh_trang_den` | `DROP` (Xóa ảnh) | 229 | `#10783` (`snow or frosty`): `p99_diff=0.0` |
| `2_cat_vien_cung_mau` | `CROP_BORDER` (Cắt viền) | 38 | `#6000` (`480×360 → 480×320`), `#9302` (`374×500 → 308×449`); `#7617` giữ nguyên |
| `3_ty_le_cuc_doan` | `DROP` (Xóa ảnh) | 34 | `#10735` (`snow or frosty`): `aspect=4.24x (500×118)` |
| `4_trung_khac_nhan` | `DROP` (Xóa sai nhãn) | 41 | Giữ `#0` (`cloudy or overcast`), xóa `#7146` (`foggy or hazy`) |
| **Tổng cộng** | **Xóa 304 / Cắt viền 38** | **342** | **Còn lại 17.735 ảnh sạch (98,31% tập gốc)** |

![Phân bố 5 lớp sau làm sạch](../outputs/weather_classification_knn_svm/cell_9_img_1.png)

![Minh họa 4 bước làm sạch dữ liệu](../outputs/weather_classification_knn_svm/cell_9_img_2.png)

## 3.2. Chia tập dữ liệu (Train / Val / Test)

Toàn bộ **17.735 ảnh sạch** được chia theo tỷ lệ **70% Train / 15% Val / 15% Test** (`stratify`, `random_seed = 0`):

| Lớp thời tiết | Ảnh gốc | Ảnh sạch | Train (70%) | Val (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cloudy or overcast` | 6.702 | 6.624 (37,35%) | 4.637 | 993 | 994 |
| `foggy or hazy` | 1.261 | 1.200 (6,77%) | 840 | 180 | 180 |
| `rain or strom` | 1.927 | 1.865 (10,52%) | 1.305 | 280 | 280 |
| `snow or frosty` | 1.875 | 1.798 (10,14%) | 1.259 | 270 | 269 |
| `sun or clear` | 6.274 | 6.248 (35,23%) | 4.373 | 937 | 938 |
| **Tổng cộng** | **18.039** | **17.735 (100%)** | **12.414** | **2.660** | **2.661** |

## 3.3. Kết quả với pixel thô trên tập Val (`k = 5`, `C = 0.1`)

Trích xuất pixel thô `16×16` RGB (768 feature) cho 17.735 ảnh sạch mất **34,3 giây**. Khi chạy thử với `k = 5` và `C = 0.1` trên tập Val (2.660 ảnh):
- **KNN (`k = 5`)**: **46,13% Accuracy** | **41,07% Macro-F1**.
- **SVM (balanced, `C = 0.1`)**: **56,32% Accuracy** | **48,98% Macro-F1**.

![Confusion matrix trên tập Val — Pixel thô](../outputs/weather_classification_knn_svm/cell_16_img_3.png)

![12 ảnh đoán sai — Pixel thô + KNN](../outputs/weather_classification_knn_svm/cell_18_img_4.png)

![12 ảnh đoán sai — Pixel thô + SVM](../outputs/weather_classification_knn_svm/cell_19_img_5.png)

**Nhận xét từ confusion matrix và 12 ảnh đoán sai (pixel thô):**
- **KNN bị kéo lệch mạnh sang `cloudy` và `foggy`**: trên confusion matrix, lớp `sun or clear` chỉ đúng **34%** (333 ảnh đoán thành `cloudy`, 204 ảnh thành `foggy`), `rain or strom` chỉ đúng **20%** và `snow or frosty` chỉ **38%**. Do 768 chiều quá lớn, khoảng cách giữa các ảnh dễ bị chi phối bởi vật thể lớn ở tiền cảnh — ví dụ `#12191` và `#11770` đều có bầu trời nắng xanh phía trên nhưng tòa nhà và đám đông chiếm gần hết khung hình nên KNN vẫn đoán sai sang `cloudy` và `rain`.
- **Ảnh bị mờ hết chi tiết khi resize về `16×16`**: hạt mưa, tuyết rơi hay đường nét công trình đều biến thành các mảng xám/trắng nhòe. Vì vậy `#8253` (mưa lớn có người che ô) bị KNN đoán thành `snow`, `#11655` (đường phủ tuyết trắng) lại bị đoán thành `foggy`, còn các cảnh sương mù có cầu và nhà cao tầng (`#7815`, `#7327`, `#7710`) bị kéo sang `cloudy`.
- **SVM (`C = 0.1`) tốt hơn KNN ở `sun` (71%) và `snow` (66%), nhưng vẫn dễ sai theo màu vật thể chính**: các ảnh chụp gần hoặc không thấy bầu trời như `#13456` (thùng gỗ trên nền sỏi), `#2989` (bãi cỏ xanh), `#3255` (hàng rào kim loại) hay `#15171` (thân tàu màu xám trắng) đều bị SVM đoán lệch theo tông màu của vật thể thay vì thời tiết; tương tự `#9672` (mưa nền trắng xóa) bị đoán thành `snow`, còn `#10157` (đường tối có xe phủ tuyết) bị đoán thành `rain`.

## 3.4. Kết quả với Histogram HSV + Sobel trên tập Val (`k = 5`, `C = 0.1`)

Trích xuất **Histogram HSV 3 dải ngang + Sobel Mean (78 feature)** mất **62,2 giây**. Bảng dưới so sánh trực tiếp hai bộ feature trên tập Val với cùng `k = 5` và `C = 0.1`:

| Bộ feature | Số chiều | Mô hình | Val Acc (%) | Val Macro-F1 (%) |
| :--- | :---: | :--- | :---: | :---: |
| Pixel thô (`16×16` RGB) | 768 | KNN (`k = 5`) | 46,13 | 41,07 |
| Pixel thô (`16×16` RGB) | 768 | SVM (balanced, `C = 0.1`) | 56,32 | 48,98 |
| **Histogram HSV + Sobel** | **78** | **KNN (`k = 5`)** | **69,96** | **63,92** |
| **Histogram HSV + Sobel** | **78** | **SVM (balanced, `C = 0.1`)** | **66,58** | **60,74** |

Nhận xét:
- Số chiều giảm gần **10 lần** (từ 768 xuống 78) nhưng kết quả tăng mạnh trên cả hai mô hình: **KNN tăng +23,83% Accuracy (+22,85% Macro-F1)**, **SVM tăng +10,26% Accuracy (+11,76% Macro-F1)**.
- Nhờ thống kê màu HSV theo 3 dải ngang kết hợp độ sắc nét Sobel, mô hình không còn phụ thuộc cứng vào tọa độ từng điểm ảnh như pixel thô. Vì vậy nhóm chọn bộ **Histogram HSV + Sobel (78 feature)** để tiếp tục dò `k` và `C` ở Bước 5.

## 3.5. Dò `k` và `C` trên tập Val

Trên bộ **Histogram HSV + Sobel (78 feature)**, nhóm dò `k ∈ {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25}` cho KNN và `C ∈ {0.001, 0.01, 0.1, 1}` cho SVM (balanced), chọn theo **Val Macro-F1**:

![Biểu đồ dò k và C trên tập Val](../outputs/weather_classification_knn_svm/cell_25_img_6.png)

- **Với KNN**: `k = 3` đạt 63,87% F1, `k = 5` đạt 63,92% F1, cao nhất tại **`k = 7`** (**70,83% Accuracy / 64,59% Macro-F1**), sau đó dao động nhẹ quanh 63,0%–64,3% khi tăng `k` lên 25. → Chọn **`k = 7`**.
- **Với SVM (balanced)**:

| Tham số `C` | Val Accuracy (%) | Val Macro-F1 (%) |
| :---: | :---: | :---: |
| `0.001` | 65,98 | 59,57 |
| **`0.01`** | **66,77** | **60,93** |
| `0.1` | 66,58 | 60,74 |
| `1` | 66,65 | 60,80 |

SVM đạt cao nhất tại **`C = 0.01`** (**66,77% Accuracy / 60,93% Macro-F1**), sau đó gần như giữ nguyên ở `C = 0.1` và `C = 1`. → Chọn **`C = 0.01`**.

## 3.6. Đánh giá trên tập Test

Dùng bộ **Histogram HSV + Sobel (78 feature)** cùng `k = 7` (KNN) và `C = 0.01` (SVM balanced) đã chọn ở Bước 5 để đánh giá trên **tập Test (2.661 ảnh)**:

| Mô hình | Tham số | Test Acc (%) | Test Macro-F1 (%) | Thời gian Train (s) | Thời gian Dự đoán (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **KNN** | **`k = 7`** | **69,45** | **63,96** | **0,00** | 0,19 |
| SVM (balanced) | `C = 0.01` | 66,89 | 60,82 | 1,19 | **0,00** |

**Chi tiết Precision / Recall / F1 từng lớp trên tập Test:**

| Lớp thời tiết (Số ảnh Test) | KNN (`k = 7`): Precision / Recall / F1 | SVM (balanced, `C = 0.01`): Precision / Recall / F1 |
| :--- | :---: | :---: |
| `cloudy or overcast` (994) | 66,91% / 72,64% / **69,66%** | 70,51% / 60,87% / 65,33% |
| `foggy or hazy` (180) | 72,99% / 55,56% / 63,09% | 51,77% / **81,11%** / **63,20%** |
| `rain or strom` (280) | 45,85% / **41,43%** / **43,53%** | 39,56% / 31,79% / 35,25% |
| `snow or frosty` (269) | 69,36% / 60,59% / **64,68%** | 54,63% / **68,03%** / 60,60% |
| `sun or clear` (938) | 78,06% / 79,64% / 78,84% | 78,77% / **80,70%** / **79,73%** |
| **Tổng thể (Accuracy / Macro-F1)** | **69,45% / 63,96%** | **66,89% / 60,82%** |

![So sánh F1 từng lớp trên tập Test](../outputs/weather_classification_knn_svm/cell_29_img_7.png)

![Confusion matrix trên tập Test — Histogram HSV + Sobel](../outputs/weather_classification_knn_svm/cell_30_img_8.png)

![12 ảnh đoán sai — Histogram HSV + Sobel + KNN](../outputs/weather_classification_knn_svm/cell_32_img_9.png)

![12 ảnh đoán sai — Histogram HSV + Sobel + SVM](../outputs/weather_classification_knn_svm/cell_33_img_10.png)

**Đánh giá kết quả và phân tích từ ảnh đoán sai (Histogram HSV + Sobel):**
- **So sánh hai mô hình**:
  - **KNN (`k = 7`) đạt hiệu năng tổng thể cao hơn** (**69,45% Accuracy / 63,96% Macro-F1**, hơn SVM +2,56% Accuracy và +3,14% Macro-F1), giữ Precision ổn định hơn ở `cloudy or overcast`, `snow or frosty` và `rain or strom`.
  - **SVM (`balanced, C = 0.01`) dự đoán gần như tức thì** (0,00s cho 2.661 ảnh) và **bắt các lớp ít ảnh tốt hơn** nhờ `class_weight = "balanced"`: Recall của `foggy or hazy` lên tới **81,11%** (146/180 ảnh) và `snow or frosty` đạt **68,03%** (183/269 ảnh), đồng thời nhỉnh hơn một chút ở `sun or clear` (79,73% F1). Đổi lại, SVM bị giảm Precision ở các lớp ít ảnh do kéo một phần ảnh `cloudy` sang `foggy`, `rain` và `snow`.
- **4 nguyên nhân đoán sai chính nhìn thấy rõ trên các ảnh mẫu**:
  1. **Trời mưa không lộ rõ qua thống kê màu và cạnh**: `rain or strom` vẫn có F1 thấp nhất (43,53% ở KNN và 35,25% ở SVM), với 36–38% số ảnh mưa bị đoán thành `cloudy or overcast`. Trên ảnh `#9541` (mưa to có người che ô, nền cây tối) và `#8340` (đường phố mưa có người mặc áo mưa), mô hình chỉ thấy tông màu xám tối giống trời nhiều mây; còn `#9460` có nền trời và màn mưa trắng sáng nên SVM lại đoán thành `snow`, `#8610` có mặt sân ướt mờ xám nên KNN đoán thành `foggy`.
  2. **Ảnh chụp cận cảnh hoặc ít thấy bầu trời**: Bộ feature dựa vào giả định dải trên là bầu trời, nên khi ảnh không có trời hoặc bị vật thể che gần hết thì dễ đoán sai — như `#13388` (thùng gỗ sát tường), `#14858` (đấu trường đá sáng màu → đoán thành `snow`), `#17513` (đập nước tông tối) ở lớp `sun`, hay `#2981`, `#5744` ở lớp `cloudy`. Ngay cả khi có bầu trời nhưng nắng gắt làm trời cháy sáng trắng như `#17189`, SVM cũng nhầm sang `cloudy`.
  3. **Sương mù có nhiều chi tiết sắc nét hoặc chụp lúc tối**: Sobel giúp tách sương mù nhờ ảnh ít cạnh, nhưng khi ảnh sương mù có nhiều cành cây đan dày ở tiền cảnh (`#6792`, `#6758`) thì giá trị Sobel tăng lên và SVM đoán nhầm sang `cloudy`; còn ảnh sương mù ban đêm có đèn xe trên đường tối (`#6772`) hoặc có chữ lớn che giữa ảnh (`#7344`) thì bị đoán sang `rain`.
  4. **Ảnh có đồng thời hai yếu tố thời tiết (gần ranh giới giữa các lớp)**: Một số ảnh thực tế mang dấu hiệu của cả hai lớp nhưng dataset chỉ gán 1 nhãn — ví dụ `#2406` nhãn là `cloudy` nhưng mặt đất phủ kín tuyết (SVM đoán `snow`); `#6786` và `#6784` nhãn là `foggy` nhưng nền dưới có tuyết trắng hoặc mây tối (KNN đoán `snow` và `rain`); `#10948` có tuyết trên cành cây nhưng nền trời phía sau xanh sáng (SVM đoán `sun`); `#3135` nhãn `cloudy` nhưng vẫn lộ mảng trời xanh sáng (KNN đoán `sun`). Ngoài ra các ảnh có watermark lớn (`#10173`) cũng gây nhiễu nhẹ cho histogram và cạnh.

---

# 4. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 4.1. Kết luận
- Đề tài đã xây dựng hoàn chỉnh chương trình phân loại 5 lớp ảnh thời tiết trên dataset `WeatherNet-05-18039` (`random_seed = 0`):
  - **Làm sạch dữ liệu** qua 4 bước và lưu cleaning log vào `cleaning_log.csv`, giữ lại **17.735 ảnh sạch**.
  - Chuyển từ **pixel thô `16×16` (768 feature)** sang **Histogram HSV 3 dải ngang + Sobel Mean (78 feature)** giúp giảm gần 10 lần số chiều và tăng mạnh kết quả trên tập Val (+22,85% Macro-F1 với KNN và +11,76% với SVM).
  - Trên **tập Test (2.661 ảnh)** với tham số chọn từ tập Val: **KNN (`k = 7`)** đạt **69,45% Accuracy / 63,96% Macro-F1**; **SVM (balanced, `C = 0.01`)** đạt **66,89% Accuracy / 60,82% Macro-F1**, dự đoán rất nhanh và có Recall cao ở lớp sương mù (81,11%) và tuyết (68,03%).

## 4.2. Hạn chế và hướng phát triển
- **Hạn chế**: Qua phân tích ảnh đoán sai, bộ feature màu + Sobel theo 3 dải vẫn chưa nhận ra được các chi tiết nhỏ như hạt mưa, ô che mưa hay mặt đường ướt; đồng thời dễ sai với ảnh chụp cận cảnh không thấy bầu trời hoặc ảnh giao thoa giữa hai kiểu thời tiết.
- **Hướng phát triển**:
  1. Thử thêm khoảng cách `Manhattan (L1)` cho KNN vì thường hợp với dữ liệu histogram.
  2. Chia ảnh thành lưới nhỏ hơn (như `3×3`) để giữ thêm thông tin vùng trung tâm ảnh.
  3. Thử nghiệm thêm các thuật toán Machine Learning cổ điển khác như Random Forest hoặc đặc trưng kết cấu (như LBP, HOG) trên cùng tập dữ liệu.

---

# TÀI LIỆU THAM KHẢO

[1] PrithivMLmods, *WeatherNet-05-18039 Dataset*, Hugging Face. Truy cập tại: https://huggingface.co/datasets/prithivMLmods/WeatherNet-05-18039

[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. Tài liệu: https://scikit-learn.org/

[3] OpenCV Team, *OpenCV Documentation (`cv2.cvtColor`, `cv2.calcHist`, `cv2.Sobel`)*. Link: https://docs.opencv.org/
