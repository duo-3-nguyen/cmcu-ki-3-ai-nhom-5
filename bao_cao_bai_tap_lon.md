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
Đề tài thực hiện bài toán **phân loại ảnh thời tiết** ngoài trời vào 5 nhóm điều kiện khác nhau. Bài toán này có thể áp dụng vào một số tình huống thực tế:
- Hỗ trợ cảnh báo thời tiết xấu (mưa lớn, sương mù dày, tuyết rơi) từ camera giao thông hoặc camera hành trình.
- Tự động phân loại, gắn nhãn ảnh chụp ngoài trời theo trạng thái thời tiết.
- Theo dõi tình trạng trời nắng hay nhiều mây tại khu vực lắp đặt camera.

## 1.2. Dữ liệu sử dụng
Tập dữ liệu là **`prithivMLmods/WeatherNet-05-18039`** trên Hugging Face gồm **18.039 ảnh**, chia thành **5 lớp**:
1. `cloudy/overcast` (nhiều mây / âm u): **6.702 ảnh** (37,15%)
2. `foggy/hazy` (sương mù): **1.261 ảnh** (6,99%)
3. `rain/storm` (mưa / bão — trong dữ liệu gốc ghi là `rain or strom`): **1.927 ảnh** (10,68%)
4. `snow/frosty` (tuyết / băng giá): **1.875 ảnh** (10,39%)
5. `sun/clear` (nắng / trời quang): **6.274 ảnh** (34,78%)

Dữ liệu có hai điểm nổi bật:
- **Mất cân bằng lớp rõ rệt**: hai lớp `cloudy` và `sun` chiếm gần 72% tổng số ảnh, trong khi `foggy` chỉ chiếm gần 7%. Vì vậy không chỉ nhìn vào *Accuracy* mà cần dùng thêm **Macro-F1** để đánh giá công bằng cho các lớp ít ảnh.
- **Ảnh không đồng nhất**: kích thước trải dài từ `90×60` đến `4863×3174` (trung vị `200×200`) và có lẫn ảnh khác hệ màu (`17.965 RGB`, `38 RGBA`, `32 ảnh xám L`, `4 ảnh P`), nên khi đọc đều chuyển về chuẩn 3 kênh `RGB`.

## 1.3. Các chức năng chính của chương trình
Chương trình trong notebook [weather_classification_knn_svm.ipynb](weather_classification_knn_svm.ipynb) gồm 7 chức năng nối tiếp nhau:
1. **Nạp và kiểm tra dữ liệu gốc**: đọc 18.039 ảnh, chuẩn hóa tên nhãn, thống kê phân bố lớp, kích thước và hệ màu.
2. **Làm sạch dữ liệu và lưu nhật ký**: lọc bỏ ảnh trắng đen, ảnh tỷ lệ cực đoan, bản sai nhãn trong các cặp ảnh trùng khác nhãn, cắt viền đen/trắng kỹ thuật thật (tránh cảnh trong nhà), xuất toàn bộ lịch sử ra [cleaning_log.csv](cleaning_log.csv) (còn **17.735 ảnh sạch**).
3. **Chia dữ liệu phân tầng**: tách **70% Train (12.414 ảnh) / 15% Validation (2.660 ảnh) / 15% Test (2.661 ảnh)** với `random_seed = 0`.
4. **Trích xuất đặc trưng ảnh**: chuyển ảnh sang vector số theo 3 cách (Baseline pixel thô → Histogram HSV 3 dải ngang → Kết hợp thêm Sobel và chỉ số sáng nhưng khác màu trắng).
5. **Huấn luyện và tinh chỉnh tham số**: chuẩn hóa đặc trưng, tìm tham số `k` (KNN) và `C` (SVM balanced) trên tập Validation.
6. **Đánh giá và phân tích lỗi**: tính Accuracy, Macro-F1, Precision/Recall từng lớp, vẽ ma trận nhầm lẫn và in trực tiếp các ảnh bị đoán sai.
7. **Dự đoán ảnh mới**: hàm `predict_weather(image)` tự động cắt viền kỹ thuật (nếu có), trích đặc trưng và trả về nhãn thời tiết kèm thời gian xử lý.

## 1.4. Các phương pháp có thể áp dụng và lý do chọn KNN, SVM
Với dữ liệu đã được chuyển thành vector đặc trưng số, một số thuật toán học máy cơ bản thường dùng gồm:

| Thuật toán | Ưu điểm | Nhược điểm |
| :--- | :--- | :--- |
| **Naive Bayes** | Chạy rất nhanh, ít tham số | Giả định các đặc trưng độc lập nhau, không đúng với các kênh màu và cạnh trong ảnh |
| **Decision Tree** | Dễ đọc luật phân chia, không cần chuẩn hóa | Dễ overfitting khi số chiều lớn |
| **Random Forest** | Ổn định, giảm overfitting tốt hơn | Mô hình lớn, nhiều tham số cần chỉnh để tối ưu |
| **KNN** | Dễ hiểu, train rất nhanh, không cần dữ liệu phải phân tách tuyến tính | Nhạy với số chiều cao và thang đo đặc trưng; lượng ảnh train lớn thì thời gian dự đoán lớn |
| **SVM** | Tìm ranh giới phân tách rõ ràng, dự đoán rất nhanh | Phụ thuộc vào khả năng phân tách tuyến tính |

**Lý do lựa chọn**: Đề tài chọn **KNN** và **SVM** vì đây là hai thuật toán cơ bản, phù hợp với chương trình học.

---

# 2. PHƯƠNG PHÁP THỰC HIỆN

## 2.1. Sơ đồ tổng thể và mạch nghiên cứu

1. Khảo sát và **làm sạch dữ liệu** theo 4 luật (xóa ảnh trắng đen, xóa ảnh tỷ lệ cực đoan, xóa bản sai nhãn ở ảnh trùng khác nhãn, cắt viền đen/trắng kỹ thuật), ghi nhật ký vào `cleaning_log.csv` trước khi chia tập dữ liệu.
2. Bắt đầu từ **baseline** đơn giản nhất: sử dụng trực tiếp vector RGB của ảnh.
3. Chia ảnh thành 3 dải ngang, dựa trên việc ảnh chụp thường có bố cục ngang (bầu trời, mặt đất) sau đó thống kê histogram hệ màu HSV của từng dải.
4. Sau khi thử trên tập Validation và đánh giá kết quả, bổ sung những đặc trưng hợp lí để tách những nhãn có mức nhầm lẫn cao.

```mermaid
flowchart TD
    A["18.039 ảnh gốc WeatherNet-05-18039"] --> A2["Làm sạch dữ liệu theo 4 luật & lưu cleaning_log.csv<br/>(Còn 17.735 ảnh sạch, đã cắt viền kỹ thuật)"]
    A2 --> B["Chia phân tầng 70% Train (12.414) / 15% Val (2.660) / 15% Test (2.661)"]
    B --> C1["Bước 1 — Baseline<br/>Pixel thô 16×16 RGB (768 chiều)"]
    B --> C2["Bước 2 — Cải tiến 1<br/>Histogram HSV 3 dải ngang (72 chiều)"]
    C2 --> C3["Bước 3 — Bổ sung những đặc trưng hợp lí<br/>(Thêm Sobel (6) + Độ sáng khác màu trắng (9))"]
    C1 --> E["Chọn tham số k (KNN), C (SVM balanced) & Ablation trên Val"]
    C3 --> E
    E --> F["Đánh giá chính thức 1 lần trên tập Test (2.661 ảnh)<br/>Accuracy, Macro-F1, Ma trận nhầm lẫn & Dự đoán mẫu"]
```

## 2.2. Phân tích thuật toán và tham số sử dụng

1. **K-Nearest Neighbors (KNN)**:
   - **Nguyên lý**: Khi gặp ảnh mới, KNN tính khoảng cách từ vector đặc trưng của ảnh đó tới toàn bộ 12.414 ảnh trong tập Train, lấy ra **`k` ảnh gần nhất** và bỏ phiếu chọn nhãn xuất hiện nhiều nhất.
   - **Các tham số ảnh hưởng trực tiếp**:
     - **Số láng giềng `k`** (thử `k ∈ {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25}`): `k` quá nhỏ khiến mô hình dễ bị nhiễu bởi vài ảnh ngoại lai; `k` quá lớn dễ khiến các lớp ít ảnh (`foggy`, `rain`) bị lớp đông (`cloudy`, `sun`) lấn át.
     - **Trọng số phiếu (`weights`)**: `uniform` cho mọi láng giềng quyền ngang nhau; `distance` ưu tiên láng giềng gần hơn (giúp giữ ranh giới tốt hơn cho lớp nhỏ).
     - **Khoảng cách (`metric`)**: bài làm dùng khoảng cách `Euclid (L2)` làm chuẩn chung và có thực nghiệm đối chiếu thêm với `Manhattan (L1)` trên Bước 2.

2. **Support Vector Machine — SVM**:
   - **Nguyên lý**: Tìm các siêu phẳng phân tách 5 lớp sao cho lề (margin) giữa các lớp rộng nhất có thể.
   - **Các tham số quan trọng**:
     - **Tham số điều chuẩn `C`** (thử `C ∈ {0.001, 0.01, 0.1, 1}`): `C` nhỏ ưu tiên lề rộng và chấp nhận một ít điểm sai trên tập Train để tránh overfitting; `C` lớn phạt nặng lỗi phân loại trên tập Train hơn.
     - **Cân bằng trọng số lớp (`balanced`)**: do tập dữ liệu mất cân bằng mạnh (`cloudy` nhiều gấp hơn 5 lần `foggy`).

## 2.3. Ba bước trích xuất đặc trưng

1. **Bước 1 — Baseline: Pixel thô RGB `16×16` (768 đặc trưng)**:
   - Thu nhỏ mọi ảnh về `16×16` rồi trải phẳng 3 kênh màu `R, G, B` thành vector `16 × 16 × 3 = 768` giá trị (chia 255 về `[0, 1]`).
   - Đóng vai trò là **baseline** (mốc so sánh ban đầu) vì chưa qua xử lý đặc trưng; nhược điểm: nhiều chiều và dễ bị ảnh hưởng bởi vị trí vật trong ảnh.

2. **Bước 2 — Histogram HSV theo 3 dải ngang (72 đặc trưng)**:
   - Ảnh ngoài trời thường có bố cục phân tầng rõ theo chiều dọc: **dải trên** là bầu trời, **dải giữa** là nhà cửa/cây cối, **dải dưới** là mặt đường/mặt đất/tuyết.
   - Giữ nguyên kích thước ảnh sau làm sạch, chuyển từ `RGB` sang **`HSV`** để tách riêng tông màu (`H`), độ đậm màu (`S`) và độ sáng (`V`). Chia ngang ảnh thành **3 dải đều nhau**, trên mỗi dải tính histogram cho từng kênh → `3 × 3 × 8 = 72` đặc trưng.

3. **Bước 3 — Thêm Sobel và độ sáng khác màu trắng vào Bước 2 (87 đặc trưng)**:
   - Hai nhóm đặc trưng bổ sung được chọn trực tiếp sau khi xem lỗi trên tập Validation (trình bày chi tiết ở mục 3.5):
     - **Sobel 3 dải ngang (6 đặc trưng)**: chuyển ảnh sang ảnh xám, tính biên ngang `|Sobel_x|` và biên dọc `|Sobel_y|` (`ksize = 3`), rồi lấy `Mean` trên từng dải (`3 × 2 = 6`). Mục đích là đo độ rõ nét của cảnh để tách ảnh sương mù mờ nhạt khỏi trời nhiều mây.
     - **Độ sáng khác màu trắng 3 dải ngang (9 đặc trưng)**: tại mỗi pixel tính tích `(V / 255) × (S / 255)`, sau đó lấy `Mean`, `Std`, `Median` trên 3 dải ngang (`3 × 3 = 9`). Pixel mây trắng sáng (`V` cao) nhưng nhạt màu (`S` thấp) sẽ cho giá trị nhỏ; còn bầu trời xanh hoặc cảnh nắng rực (`V` và `S` cùng cao) sẽ cho giá trị lớn.
   - Ghép vào Bước 2 thu được `72 + 6 + 9 = 87` đặc trưng.

## 2.4. Chia dữ liệu, chuẩn hóa và công cụ
- **Chia dữ liệu**: sau khi làm sạch còn 17.735 ảnh, chia phân tầng `70% Train (12.414) / 15% Val (2.660) / 15% Test (2.661)`, cố định `random_seed = 0`.
- **Chuẩn hóa**: `StandardScaler` chỉ `fit` trên tập Train rồi `transform` cho Val và Test để tránh rò rỉ dữ liệu.
- **Công cụ**: Python 3 trên Jupyter Notebook, dùng các thư viện `datasets`, `opencv-python`, `numpy`, `pandas`, `scikit-learn` và `matplotlib`.

---

# 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

## 3.1. Phân bố dữ liệu và ảnh mẫu

![Phân bố số lượng ảnh theo 5 lớp thời tiết](outputs/weather_classification_knn_svm/cell_4_img_1.png)

![Ảnh mẫu đại diện cho 5 lớp thời tiết](outputs/weather_classification_knn_svm/cell_4_img_2.png)

Tập dữ liệu gốc gồm **18.039 ảnh** với hai lớp chiếm đa số là `cloudy/overcast` (37,15%) và `sun/clear` (34,78%), trong khi ba lớp thời tiết xấu (`foggy/hazy`, `rain/storm`, `snow/frosty`) chỉ chiếm từ 6,99% đến 10,68%.

## 3.2. Clean

Khi rà soát trực tiếp tập ảnh gốc thu thập từ Internet, nhóm phát hiện một số loại ảnh nhiễu làm sai lệch đặc trưng màu HSV, bố cục 3 dải ngang hoặc gây mâu thuẫn nhãn. Chương trình thực hiện tự động **4 luật làm sạch** và lưu đầy đủ nhật ký xử lý vào tệp [cleaning_log.csv](cleaning_log.csv):

1. **Ảnh trắng đen → xóa ảnh (`1_anh_trang_den` — 229 ảnh)**: Tính độ lệch lớn nhất giữa 3 kênh màu `max(|R-G|, |G-B|, |R-B|)` tại mỗi pixel; nếu phân vị 99% `p99 <= 2` thì loại bỏ (ví dụ ảnh **`#10783`** nhãn `snow/frosty` lưu ở hệ `RGB` nhưng thực tế `R = G = B`). Trong 229 ảnh bị xóa chỉ có 32 ảnh hệ `L`, còn tới 197 ảnh ẩn dưới định dạng `RGB`. Ngưỡng chặt `p99 <= 2` giúp xóa đúng ảnh đen trắng (vốn làm kênh `S = 0, H = 0` vô nghĩa) mà không xóa nhầm ảnh sương mù hay tuyết thật.
2. **Ảnh có viền đen hoặc trắng → xóa viền (`2_xoa_vien_den_trang` — 23 ảnh)**: Chỉ cắt bỏ phần viền khi phát hiện **dải màu phẳng, đồng nhất ở cả hai cạnh đối diện** (viền đen letterbox/pillarbox: `mean < 6, std < 3,5`, độ dày hai bên lệch không quá 3 lần như ảnh **`#6000`** cắt từ `480×360` còn `480×320`; hoặc khung trắng Polaroid: `mean > 250, std < 3,5` như ảnh **`#9302`** cắt từ `374×500` còn `308×449`). Nhờ điều kiện đối xứng và độ phẳng nghiêm ngặt, các ảnh chụp cảnh trong nhà nhìn qua khung cửa sổ tối như **`#7617`** (`foggy/hazy`) hay ảnh bầu trời trắng/nền tuyết tự nhiên đều **được giữ nguyên**, không bị cắt nhầm.
3. **Ảnh tỷ lệ cực đoan → xóa ảnh (`3_ty_le_cuc_doan` — 34 ảnh)**: Loại bỏ các ảnh panorama quá dẹt/hẹp có tỷ lệ `max(W, H) / min(W, H) > 2,5` (ví dụ ảnh **`#10735`** kích thước `500×118`, tỷ lệ `4,24` lần; toàn tập có 36 ảnh tỷ lệ `> 2,5`, trong đó 2 ảnh đã thuộc nhóm trắng đen ở trên) vì bị biến dạng mạnh khi đưa về `16×16` và làm lệch tỷ lệ 3 dải ngang.
4. **Ảnh trùng nhưng khác nhãn → xóa bản có nhãn sai (`4_trung_khac_nhan` — 41 ảnh từ 38 nhóm xung đột)**: Gom nhóm ảnh trùng/gần trùng bằng `dHash (64-bit)` kết hợp kiểm tra sai khác `MAE < 8` trên bản thu nhỏ `64×64`, phát hiện **38 nhóm ảnh giống nhau nhưng bị gắn 2 nhãn khác nhau**. Nhóm kiểm tra trực tiếp từng cặp để giữ lại 1 ảnh mang nhãn đúng và xóa các bản mang nhãn sai (ví dụ cặp **`#0`** nhãn `cloudy/overcast` và **`#7146`** nhãn `foggy/hazy` là cùng một bức ảnh bầu trời nhiều mây hửng nắng → giữ `#0`, xóa `#7146`).

![Minh họa 4 luật làm sạch dữ liệu và đối chứng giữ nguyên ảnh indoor (#7617)](outputs/weather_classification_knn_svm/cell_6_img_3.png)

**Tổng hợp kết quả làm sạch từ [cleaning_log.csv](cleaning_log.csv) (327 dòng ghi nhận):**

| Luật làm sạch (`rule`) | Hành động (`action`) | Số ảnh xử lý | Ví dụ tiêu biểu trong `cleaning_log.csv` |
| :--- | :---: | :---: | :--- |
| `1_anh_trang_den` | `DROP` (Xóa ảnh) | 229 | `#10783` (`snow/frosty`): `p99_rgb_diff=0.0 (mode=RGB)` |
| `2_xoa_vien_den_trang` | `CROP_BORDER` (Xóa viền) | 23 | `#6000` (`480×360 → 480×320`), `#9302` (`374×500 → 308×449`); `#7617` indoor giữ nguyên |
| `3_ty_le_cuc_doan` | `DROP` (Xóa ảnh) | 34 | `#10735` (`snow/frosty`): `aspect=4.24x (500×118)` |
| `4_trung_khac_nhan` | `DROP` (Xóa bản sai nhãn) | 41 | Xóa `#7146` (`foggy/hazy`), giữ `#0` (`cloudy/overcast`) |
| **Tổng cộng** | **Xóa 304 / Cắt viền 23** | **327** | **Còn lại 17.735 ảnh sạch (98,31% tập gốc)** |

Phân bố 5 lớp sau làm sạch: `cloudy/overcast` **6.624 ảnh** (37,35%), `sun/clear` **6.248 ảnh** (35,23%), `rain/storm` **1.865 ảnh** (10,52%), `snow/frosty` **1.798 ảnh** (10,14%) và `foggy/hazy` **1.200 ảnh** (6,77%). Tập sạch được chia phân tầng (`random_seed = 0`) thành **12.414 ảnh Train / 2.660 ảnh Validation / 2.661 ảnh Test**.

## 3.3. Kết quả Bước 1 Baseline

Ở **Bước 1 — Baseline**, toàn bộ 17.735 ảnh sạch được thu nhỏ về `16×16` RGB (768 chiều, thời gian trích xuất **7,8 giây**). Kết quả tốt nhất trên tập Validation (2.660 ảnh):
- **KNN (`k = 5`)**: đạt **46,13% Accuracy** và **41,05% Macro-F1**.
- **SVM (balanced, `C = 0.001`)**: đạt **58,91% Accuracy** và **51,18% Macro-F1**.

Nhận xét: Dùng trực tiếp pixel thô cho kết quả khá thấp, đặc biệt với KNN (kém SVM hơn 10% Macro-F1). Nguyên nhân là hai bức ảnh cùng thời tiết nhưng khác bố cục nhà cửa, cây cối sẽ lệch nhau ở từng tọa độ pixel; đồng thời không gian 768 chiều làm khoảng cách Euclid bị loãng.

## 3.4. Kết quả Bước 2 (và so sánh)

Sang **Bước 2**, ảnh được giữ nguyên độ phân giải sau làm sạch, chia làm 3 dải ngang và thống kê Histogram HSV 8 bins/kênh (72 chiều, thời gian trích xuất **16,5 giây**). So sánh trực tiếp với Bước 1 trên tập Validation (2.660 ảnh):

| Bộ đặc trưng | Số chiều | KNN Val Acc / F1 (%) | SVM (balanced) Val Acc / F1 (%) |
| :--- | :---: | :---: | :---: |
| Bước 1 — Baseline (Pixel `16×16` RGB) | 768 | 46,13 / 41,05 (`k=5`) | 58,91 / 51,18 (`C=0.001`) |
| **Bước 2 — Histogram HSV 3 dải ngang** | **72** | **68,91 / 60,45** (`k=7`) | **63,05 / 55,45** (`C=0.01`) |
| **Mức cải thiện (Bước 2 − Bước 1)** | **−696 chiều** | **+22,78 / +19,40** | **+4,14 / +4,27** |

Chỉ riêng việc chuyển từ pixel thô sang Histogram HSV 3 dải đã giảm hơn 10 lần số chiều nhưng giúp **KNN tăng vọt +19,40% Macro-F1** (vượt lên dẫn trước SVM) và **SVM tăng +4,27% Macro-F1**. Lý do là đặc trưng thống kê màu theo từng dải (trời / cảnh vật / mặt đất) không còn phụ thuộc vị trí cụ thể của vật thể trong ảnh.

Để kiểm chứng thêm đặc tính của hai thuật toán đã nêu ở mục 2.2, nhóm thực hiện hai phép đối chiếu ngay trên tập Validation:

**a) Ảnh hưởng của chuẩn hóa (`StandardScaler`) khi đặc trưng cùng thang đo (Bước 2) vs khác thang đo (Bước 3):**

| Bộ đặc trưng | Mô hình | Không chuẩn hóa (Val Acc / F1) | Có `StandardScaler` (Val Acc / F1) |
| :--- | :--- | :---: | :---: |
| Bước 2 — Hist HSV (72 chiều, cùng miền `[0, 1]`) | KNN (`k=7`) | 69,29% / 61,38% | 68,91% / 60,45% |
| Bước 2 — Hist HSV (72 chiều, cùng miền `[0, 1]`) | SVM (balanced, `C=0.01`) | 63,01% / 54,62% | 63,05% / 55,45% |
| Bước 3 — Kết hợp (87 chiều, ghép thêm Sobel thang lớn) | KNN (`k=5`) | **44,81% / 39,70%** | **71,69% / 65,10%** |
| Bước 3 — Kết hợp (87 chiều, ghép thêm Sobel thang lớn) | SVM (balanced, `C=0.1`) | 67,33% / 61,77% | 67,41% / 61,92% |

Ở Bước 2 mọi cột đều là tỷ lệ histogram trong `[0, 1]` nên có hay không chuẩn hóa chênh lệch rất nhỏ (~0,8–0,9%). Nhưng sang Bước 3 khi ghép thêm **Sobel** (biên độ lớn hơn nhiều lần), nếu bỏ `StandardScaler` thì **KNN lập tức tụt 25,40% Macro-F1** (từ 65,10% xuống 39,70%) do khoảng cách Euclid bị 6 cột Sobel lấn át hoàn toàn; trong khi SVM gần như không bị ảnh hưởng (61,77% vs 61,92%) nhờ tự điều chỉnh trọng số cho từng chiều.

**b) Ảnh hưởng của trọng số và độ đo khoảng cách với KNN trên Bước 2 (Val, `k=7`, đã chuẩn hóa):**

| Khoảng cách | Trọng số (`weights`) | Val Accuracy (%) | Val Macro-F1 (%) |
| :--- | :--- | :---: | :---: |
| Euclid (`L2`) | `uniform` | 68,12 | 59,04 |
| Euclid (`L2`) | `distance` | 68,91 | 60,45 |
| Manhattan (`L1`) | `uniform` | 68,95 | 61,07 |
| **Manhattan (`L1`)** | **`distance`** | **69,92** | **62,80** |

Kết quả cho thấy trọng số `distance` luôn tốt hơn `uniform` (+1,41% F1 ở L2 và +1,73% F1 ở L1), và khoảng cách `Manhattan (L1)` hợp với dữ liệu histogram hơn `Euclid (L2)` (+2,35% F1). Trong các bước so sánh chính bên dưới, bài làm vẫn giữ cố định `Euclid (L2)` + `distance` để đối chiếu nhất quán qua cả 3 bước.

## 3.5. Phân tích lỗi của Bước 2 trên tập Validation để đề xuất Bước 3

Xem chi tiết kết quả Bước 2 (`Histogram HSV 3 dải + KNN k=7`) trên **tập Validation (2.660 ảnh)**:
- Lớp `sun/clear` đạt F1 **80,29%**, `cloudy/overcast` đạt **69,44%**, `snow/frosty` đạt **63,14%**, nhưng `foggy/hazy` chỉ đạt **56,03%** (Recall 43,89%) và thấp nhất là `rain/storm` đạt **33,33%** (Recall 27,86%).
- Các cặp nhầm lẫn lớn nhất trên Validation gồm:
  1. `cloudy → sun`: **155 ảnh** (15,6%) và `sun → cloudy`: **131 ảnh** (14,0%)
  2. `rain → cloudy`: **128 ảnh** (45,7%)
  3. `foggy → cloudy`: **66 ảnh** (36,7%)
  4. `snow → cloudy`: **64 ảnh** (23,7%) và `cloudy → rain`: **63 ảnh** (6,3%)

![10 ảnh đoán sai trên tập Validation của Bước 2](outputs/weather_classification_knn_svm/cell_12_img_4.png)

Quan sát trực tiếp 10 ảnh đoán sai trên tập Validation (hình trên) thấy rõ hai nguyên nhân chính:
1. **Ảnh `foggy` (và một phần `rain`) bị đoán thành `cloudy`** (cột 2 và cột 3): ảnh đường cao tốc mờ sương hay đền đài xa trong sương mù dày đều có tông xám nhạt giống ngày âm u nên histogram màu không tách được; nhưng nhìn bằng mắt thấy rõ ảnh sương mù **mờ nhòe, rất ít đường biên sắc nét** → đề xuất thêm **Sobel (Mean)** trên 3 dải ngang.
2. **Nhầm qua lại giữa `cloudy` và `sun`** (cột 1 và cột 5): ảnh nhiều mây có bầu trời sáng qua mái vòm hoặc sườn núi sáng (cột 1) dễ bị kéo sang `sun`; ngược lại ảnh nắng ngoài bãi biển bị bóng dù che hoặc có ngôi nhà tường trắng lớn dưới rừng cây (cột 5) lại bị đoán nhầm thành `cloudy` → đề xuất thêm chỉ số **độ sáng khác màu trắng `(V/255) × (S/255)`** để phân biệt vùng mây/tường trắng (`V` cao, `S` thấp) với bầu trời xanh và cảnh nắng (`V` cao, `S` cao).

Hình dưới minh họa các đặc trưng trích xuất trên một ảnh nắng mẫu của tập Train: bản đồ **Sobel** (góc dưới trái) tách bạch rõ vùng tòa nhà, cửa sổ, cột thuyền nhiều chi tiết cạnh với nền trời phẳng; còn bản đồ **`(V/255) × (S/255)`** (góc dưới phải) giữ giá trị cao ở nền trời và các mảng tường màu rực, đồng thời hạ thấp vùng nhà trắng nhạt màu và vùng bóng tối.

![Minh họa các loại đặc trưng trích xuất từ ảnh thời tiết](outputs/weather_classification_knn_svm/cell_14_img_5.png)

## 3.6. Đánh giá kết quả đặc trưng được thêm vào

Thời gian trích xuất phần đặc trưng bổ sung trên 17.735 ảnh sạch lần lượt là **13,7 giây** cho Sobel Mean (6 chiều) và **40,5 giây** cho Độ sáng khác màu trắng (9 chiều) — tổng cộng bộ Bước 3 (87 chiều) mất **70,7 giây** (~4,0 ms/ảnh). Bảng dưới đây kiểm chứng đóng góp từng phần trên tập Validation (2.660 ảnh):

| Bộ đặc trưng | Số chiều | KNN Val Acc (%) | KNN Val Macro-F1 (%) | SVM Val Acc (%) | SVM Val Macro-F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bước 2: Hist HSV 3 dải | 72 | 68,91 | 60,45 | 63,05 | 55,45 |
| Hist HSV + Sobel (Mean) | 78 | 70,86 | 64,60 | 66,80 | 60,99 |
| Hist HSV + Sáng khác màu trắng | 81 | 70,68 | 61,20 | 64,40 | 57,56 |
| **Bước 3: Hist HSV + Sobel + Sáng k.trắng** | **87** | **71,69** | **65,10** | **67,41** | **61,92** |

Đối chiếu **F1 từng lớp trên Validation (KNN)** để kiểm tra từng đặc trưng có khắc phục đúng lỗi mục tiêu hay không:

| Lớp thời tiết | Bước 2 (Hist HSV) | + Sobel | + Sáng k.trắng | Bước 3 (Cả hai) | Tăng (B3 − B2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cloudy/overcast` | 69,44% | 70,94% | 71,12% | **72,23%** | **+2,79%** |
| `foggy/hazy` | 56,03% | 63,33% | 55,68% | **63,90%** | **+7,87%** |
| `rain/storm` | 33,33% | 44,20% | 33,58% | **43,62%** | **+10,29%** |
| `snow/frosty` | 63,14% | 62,94% | 63,79% | **63,03%** | −0,11% |
| `sun/clear` | 80,29% | 81,60% | 81,83% | **82,71%** | **+2,43%** |

Kết quả hoàn toàn khớp với phân tích ở mục 3.5:
- **Thêm Sobel (Mean)** tạo cú hích lớn cho hai lớp thiếu thông tin độ nét: `rain/storm` tăng **+10,87%** (33,33% → 44,20%) và `foggy/hazy` tăng **+7,30%** (56,03% → 63,33%).
- **Thêm độ sáng khác màu trắng** cải thiện trực tiếp cặp hay nhầm lẫn sáng–trắng là `cloudy` (**69,44% → 71,12%**) và `sun` (**80,29% → 81,83%**), đồng thời giữ tốt lớp `snow` (**63,79%**).
- **Kết hợp cả hai (Bước 3)** đạt điểm Validation cao nhất trên cả KNN (**71,69% Acc / 65,10% F1**) và SVM (**67,41% Acc / 61,92% F1**).

## 3.7. Chọn tham số K và C

Nhóm quét toàn bộ lưới **`k ∈ {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25}`** cho KNN và **`C ∈ {0.001, 0.01, 0.1, 1}`** cho SVM (balanced) trên tập Validation, chọn bộ tham số đạt **Validation Macro-F1** cao nhất:

![Biểu đồ chọn tham số k và C trên tập Validation](outputs/weather_classification_knn_svm/cell_15_img_6.png)

| Bộ đặc trưng | Số chiều | KNN: `k` tốt nhất | KNN Val Acc / F1 (%) | SVM: `C` tốt nhất | SVM Val Acc / F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Bước 1: Baseline (Pixel `16×16`) | 768 | `5` | 46,13 / 41,05 | `0.001` | 58,91 / 51,18 |
| Bước 2: Hist HSV 3 dải | 72 | `7` | 68,91 / 60,45 | `0.01` | 63,05 / 55,45 |
| Hist HSV + Sobel (Mean) | 78 | `7` | 70,86 / 64,60 | `0.01` | 66,80 / 60,99 |
| Hist HSV + Sáng khác màu trắng | 81 | `13` | 70,68 / 61,20 | `0.01` | 64,40 / 57,56 |
| **Bước 3: Hist HSV + Sobel + Sáng k.trắng** | **87** | **`5`** | **71,69 / 65,10** | **`0.1`** | **67,41 / 61,92** |

Nhận xét từ biểu đồ:
- **Với KNN**: ở `k = 3` điểm luôn thấp hơn do dễ bị nhiễu bởi láng giềng cá biệt (Bước 3 đạt 63,39% F1); kết quả tăng lên đỉnh ở vùng **`k = 5–13`** (Bước 3 đạt đỉnh tại `k = 5` với 65,10% F1 và duy trì rất sát quanh 64,6–64,9% tới `k = 21`), sau đó giảm dần ở `k = 23–25` khi hai lớp đông bắt đầu lấn át các lớp ít ảnh.
- **Với SVM (balanced)**: ở Baseline 768 chiều, tăng `C` từ `0.001` lên `1` làm Macro-F1 giảm đều từ **51,18% xuống 48,61%** do không gian nhiều chiều dễ bị overfitting khi phạt lỗi quá gắt; ngược lại ở Bước 3 (87 chiều gọn và sạch hơn), Macro-F1 tăng từ **60,82%** (`C = 0.001`) lên đỉnh **61,92%** tại **`C = 0.1`** rồi giữ ổn định ở `C = 1` (61,89%).

## 3.8. Kết quả chính thức trên tập Test

Sau khi cố định bộ đặc trưng và tham số từ tập Validation, chương trình đánh giá đúng một lần trên **tập Test giữ kín (2.661 ảnh)**:

| Bộ đặc trưng | Số chiều | Mô hình | Tham số | Test Acc (%) | Test Macro-F1 (%) | Train (s) | Dự đoán Test (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Bước 1: Baseline (Pixel `16×16`) | 768 | KNN | `k=5` | 46,37 | 41,30 | 0,01 | 0,97 |
| Bước 1: Baseline (Pixel `16×16`) | 768 | SVM | `C=0.001` | 58,29 | 50,81 | 16,69 | 0,01 |
| Bước 2: Hist HSV 3 dải | 72 | KNN | `k=7` | 68,02 | 60,45 | 0,00 | 0,19 |
| Bước 2: Hist HSV 3 dải | 72 | SVM | `C=0.01` | 63,55 | 55,74 | 0,68 | 0,00 |
| **Bước 3: Hist HSV + Sobel + Sáng k.trắng** | **87** | **KNN** | **`k=5`** | **70,39** | **65,16** | **0,00** | **0,20** |
| Bước 3: Hist HSV + Sobel + Sáng k.trắng | 87 | SVM | `C=0.1` | 69,07 | 63,72 | 1,69 | 0,00 |

![So sánh Test Accuracy và Test Macro-F1 qua 3 bước](outputs/weather_classification_knn_svm/cell_17_img_7.png)

**Chi tiết từng lớp trên tập Test ở Bước 3 (87 chiều):**

| Lớp thời tiết (Số ảnh Test) | KNN (`k=5`): Precision / Recall / F1 | SVM (balanced, `C=0.1`): Precision / Recall / F1 |
| :--- | :---: | :---: |
| `cloudy/overcast` (994) | 67,66% / 72,84% / **70,16%** | 71,64% / 62,78% / 66,92% |
| `foggy/hazy` (180) | 72,48% / 60,00% / 65,65% | 55,02% / **82,22%** / **65,92%** |
| `rain/storm` (280) | 46,75% / **41,07%** / **43,73%** | 43,31% / 39,29% / 41,20% |
| `snow/frosty` (269) | 70,12% / 62,83% / **66,27%** | 57,63% / **68,77%** / 62,71% |
| `sun/clear` (938) | 79,27% / 80,70% / 79,98% | 81,50% / **82,20%** / **81,85%** |
| **Tổng thể (Accuracy / Macro-F1)** | **70,39% / 65,16%** | **69,07% / 63,72%** |

![Ma trận nhầm lẫn trên tập Test cho cả 6 mô hình](outputs/weather_classification_knn_svm/cell_18_img_8.png)

**1. Đánh giá các điểm đạt được:**
- **Cải thiện rõ ràng và nhất quán qua cả 3 bước**: từ Baseline lên Bước 3 trên tập Test, KNN tăng từ **46,37% → 70,39% Accuracy** (+24,02%) và **41,30% → 65,16% Macro-F1** (+23,86%); SVM tăng từ **58,29% → 69,07% Accuracy** (+10,78%) và **50,81% → 63,72% Macro-F1** (+12,91%).
- **Hiệu quả rõ rệt của bước làm sạch dữ liệu**: việc loại bỏ 229 ảnh trắng đen và 41 bản trùng sai nhãn giúp siêu phẳng của SVM không còn bị nhiễu kéo lệch, đưa kết quả SVM trên Test tiến rất sát KNN (**69,07% vs 70,39% Acc**), thậm chí SVM nhỉnh hơn ở lớp `sun/clear` (**81,85% F1**) và `foggy/hazy` (**65,92% F1**).
- **Khắc phục đúng điểm yếu của Bước 2**: ở KNN trên tập Test, Recall lớp `foggy` tăng từ **44% (Bước 2) lên 60% (Bước 3)** và lớp `rain` tăng từ **31% lên 41%**. Trong khi đó **SVM** phát huy thế mạnh phát hiện lớp ít ảnh với Recall `foggy` lên tới **82,22%**, `snow` đạt **68,77%** và thời gian dự đoán 2.661 ảnh gần như tức thời (0,00s).

**2. Phân tích các ca đoán sai còn lại trên tập Test:**

![10 ảnh đoán sai còn lại trên tập Test của mô hình tốt nhất](outputs/weather_classification_knn_svm/cell_19_img_9.png)

Nhìn vào ma trận nhầm lẫn và 10 ảnh đoán sai của mô hình tốt nhất (`Bước 3 + KNN k=5`):
- **`rain/storm` vẫn là lớp khó phân loại nhất** (F1 43,73%, còn **106/280 ảnh — 37,9%** bị đoán thành `cloudy`): như hai ảnh quảng trường và Khải Hoàn Môn ở cột 3, cảnh sau mưa có bầu trời xám và độ nét công trình gần như trùng với ngày nhiều mây âm u; đặc trưng thống kê theo dải chưa bắt được chi tiết hạt mưa nhỏ hoặc vệt phản chiếu trên mặt đường.
- **Nhầm lẫn hai chiều giữa `sun` và `cloudy`** (`sun → cloudy`: 155 ảnh — 16,5%; `cloudy → sun`: 139 ảnh — 14,0%): ảnh nhiều mây nhưng có mảng cỏ xanh và nền trời sáng ở góc (cột 1) dễ bị kéo sang `sun`; ngược lại ảnh trời nắng nhưng chụp cận cảnh sân gỗ, hàng cây hoặc ngôi nhà che khuất gần hết bầu trời xanh (cột 5) lại bị kéo sang `cloudy`.
- **Một phần ảnh `foggy` (26,1%) và `snow` (14,1%) vẫn rơi vào `cloudy`**: xảy ra khi ảnh sương mù có tiền cảnh hàng cây nhiều cành nhánh làm tăng giá trị Sobel (cột 2), hoặc ảnh tuyết đang tan lấm tấm trên đường phố/đường ray dưới bầu trời xám (cột 4).

**3. Demo chức năng dự đoán ảnh mới (`predict_weather`):**

Thử nghiệm hàm dự đoán hoàn chỉnh (tự động kiểm tra cắt viền kỹ thuật, trích xuất 87 đặc trưng Bước 3 và dự đoán bằng `KNN k=5`) trên 5 ảnh đại diện thuộc 5 lớp trong tập Test:

| Mã ảnh gốc | Nhãn thật | Nhãn dự đoán | Kết quả | Thời gian xử lý |
| :---: | :--- | :--- | :---: | :---: |
| `#4604` | `cloudy/overcast` | `cloudy/overcast` | Đúng | 15,3 ms |
| `#7589` | `foggy/hazy` | `foggy/hazy` | Đúng | 27,2 ms |
| `#9187` | `rain/storm` | `cloudy/overcast` | Sai | 39,1 ms |
| `#11045` | `snow/frosty` | `snow/frosty` | Đúng | 40,5 ms |
| `#12035` | `sun/clear` | `sun/clear` | Đúng | 40,4 ms |

Thời gian xử lý trọn gói cho một ảnh bất kỳ chỉ khoảng **15–41 ms**, đáp ứng tốt nhu cầu phân loại trực tiếp từng ảnh đầu vào.

---

# 4. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

## 4.1. Kết luận
- Đề tài đã xây dựng hoàn chỉnh quy trình phân loại 5 lớp ảnh thời tiết trên tập `WeatherNet-05-18039` (`random_seed = 0`), bắt đầu từ bước **làm sạch dữ liệu có kiểm soát** (xóa ảnh trắng đen, ảnh tỷ lệ cực đoan, bản sai nhãn trong các cặp ảnh trùng khác nhãn và cắt viền đen/trắng kỹ thuật, lưu nhật ký vào `cleaning_log.csv`, giữ lại **17.735 ảnh sạch**) rồi phát triển đặc trưng theo lộ trình 3 bước:
  1. **Bước 1 — Baseline (Pixel `16×16` RGB, 768 chiều)**: trên Test đạt cao nhất **58,29% Acc / 50,81% Macro-F1** (SVM balanced).
  2. **Bước 2 — Histogram HSV 3 dải ngang (72 chiều)**: trên Test tăng lên **68,02% Acc / 60,45% Macro-F1** (KNN).
  3. **Bước 3 — Thêm Sobel (Mean) và độ sáng khác màu trắng (87 chiều)**: đạt kết quả cao nhất toàn bài với **KNN (`k=5`)** ở mức **70,39% Acc / 65,16% Macro-F1**, còn **SVM (balanced, `C=0.1`)** bám rất sát với **69,07% Acc / 63,72% Macro-F1** và vượt trội về tốc độ dự đoán lẫn khả năng phát hiện lớp hiếm (`foggy` Recall 82,22%, `snow` Recall 68,77%).
- Các thực nghiệm đối chiếu trên Validation khẳng định vai trò thiết yếu của **`StandardScaler`** khi kết hợp các đặc trưng khác thang đo (giúp KNN tránh tụt 25,40% Macro-F1) và chứng minh cả **Sobel** lẫn **độ sáng khác màu trắng** đều giải quyết đúng những lỗi đặc thù của Bước 2.

## 4.2. Hạn chế và hướng phát triển
- **Hạn chế**: Lớp `rain/storm` còn dễ nhầm với `cloudy/overcast`; cách chia 3 dải ngang giảm hiệu quả khi ảnh chụp cận cảnh hoặc bị công trình, cây cối che khuất bầu trời.
- **Hướng phát triển**:
  1. Áp dụng khoảng cách **`Manhattan (L1)`** cho KNN trên bộ đặc trưng Bước 3 (đã giúp Bước 2 tăng +2,35% Macro-F1 trên Validation).
  2. Chia ảnh thành lưới nhỏ hơn (như `3×3`) để giữ tốt hơn thông tin vùng trung tâm ở các ảnh sương mù xa hoặc ảnh chụp cận.
  3. Thử nghiệm thêm các mô hình cây kết hợp như Random Forest hoặc XGBoost trên bộ đặc trưng 87 chiều của Bước 3.

---

# TÀI LIỆU THAM KHẢO

[1] PrithivMLmods, *WeatherNet-05-18039 Dataset*, Hugging Face. Truy cập tại: https://huggingface.co/datasets/prithivMLmods/WeatherNet-05-18039

[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. Tài liệu: https://scikit-learn.org/

[3] OpenCV Team, *OpenCV Documentation (`cv2.cvtColor`, `cv2.calcHist`, `cv2.Sobel`)*. Link: https://docs.opencv.org/
