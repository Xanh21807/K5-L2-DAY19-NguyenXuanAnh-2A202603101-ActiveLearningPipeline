# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline` và tất cả các vòng `round0`–`round3`, cấu hình `epochs=50`, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh test từ 3 đoạn ghi (`R04`, `R05`, `R06`), tổng cộng 102 box: `car`: 77, `truck`: 12, `pedestrian`: 13.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `tools/al.py init --seed 42` để chọn 20 ảnh trải đều qua cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`, `R10`), đảm bảo các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu (31 `car`, 6 `truck`, 9 `pedestrian`) bao phủ nhiều bối cảnh ánh sáng và góc đường khác nhau thay vì tập trung vào một đoạn video.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng thống nhất [GUIDELINE.md](docs/GUIDELINE.md) cho bộ test và cả 4 vòng train:
  - Không gán rơ-moóc khung lưới/thùng kéo đứng sau hoặc che xe kéo (như `d19_246.jpg`, `d19_230.jpg`), xe buýt/shuttle cỡ lớn (như `d19_084.jpg`) và người đang ngồi đạp xe đạp (như `d19_253.jpg`).
  - Với xe đỗ nối đuôi và bị che một phần (như `d19_019.jpg` ở `round3`), chỉ vẽ 1 box cho mỗi xe còn nhận diện được lớp và xóa các pre-label trùng lặp lên cùng vật thể.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.589 | 0.786 | 0.755 | 0.770 | 0.849 | 0.430 | 0.487 |
| round0 | 20 | 0.441 | 0.778 | 0.618 | 0.689 | 0.785 | 0.127 | 0.411 |
| round1 | 35 | 0.551 | 0.792 | 0.784 | 0.788 | 0.852 | 0.408 | 0.394 |
| round2 | 50 | 0.563 | 0.808 | 0.784 | 0.796 | 0.889 | 0.344 | 0.457 |
| round3 | 65 | 0.580 | 0.794 | 0.794 | 0.794 | 0.858 | 0.400 | 0.484 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 5 / 3 / 14 / 6 | `d19_246.jpg` (uncertainty `0.9304`): có rơ-moóc lưới đen lớn ở giữa làn xe che xe kéo và nhiều xe ngược sáng ở bên trái khiến model sinh nhiều box với độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 44 / 0 / 1 / 7 / 2 | `d19_230.jpg` (uncertainty `0.8858`): xuất hiện rơ-moóc dưới tán cây loang bóng râm đậm cùng pickup tối màu đỗ lề phải và người đi bộ ở xa lề trái. |
| round3 | 15 / 15 | 28 / 1 / 0 / 1 / 1 | `d19_019.jpg` (uncertainty `0.6805`): nhiều xe đỗ sát và che khuất nhau một phần (minivan bạc, van trắng, xe tải phía sau) nên model phân vân giữa `car` và `truck`, tạo 2 box chồng nhau. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - `baseline` (trọng số COCO, 0 ảnh train) đạt `mAP50 = 0.589`, `Precision = 0.786`, `Recall = 0.755`, `F1 = 0.770` (`AP50 car = 0.849`, `truck = 0.430`, `pedestrian = 0.487`).
  - Ở `round0` (20 ảnh, `freeze=23`), `mAP50` giảm xuống `0.441` do đầu phát hiện mới khởi tạo lại trên 3 lớp với tập dữ liệu quá nhỏ (chỉ 6 box `truck` và 9 box `pedestrian`), khiến `Recall` tụt từ `0.755` xuống `0.618`.
  - Qua các vòng active learning, chất lượng tăng rõ rệt từ `round0` (`0.441`) lên `round1` (`0.551`), `round2` (`0.563`) và `round3` (`0.580`). Ở `round3` (65 ảnh), `Precision` (`0.794`), `Recall` (`0.794`) và `F1` (`0.794`) đều vượt `baseline` (`0.786` / `0.755` / `0.770`), đặc biệt `AP50 car` đạt `0.858` (đỉnh `0.889` ở `round2`), vượt `baseline` (`0.849`). Tuy nhiên `mAP50` tổng ở `round3` (`0.580`) vẫn thấp hơn nhẹ so với `baseline` (`0.589`) chủ yếu vì `AP50 truck` mới đạt `0.400` so với `0.430`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất trong quá trình active learning:** Nếu tính từ `round0` đến `round3`, `truck` tăng mạnh nhất về `AP50` (từ `0.127` lên `0.400`, `+0.273`, và `F1` từ `0.222` lên `0.556`); so với `baseline`, `car` là lớp cải thiện tốt và ổn định nhất (`0.849` → `0.889` ở `round2`, `0.858` ở `round3`). Nguyên nhân là `car` chiếm đa số trong dữ liệu train (tổng cộng 168 box qua 4 vòng), nên model nhanh chóng khớp với quy ước box và phân biệt tốt các góc xe con.
  - **Kém nhất:** `truck` (`AP50 = 0.400` ở `round3`, thấp hơn `baseline` `0.430`) và `pedestrian` (`AP50 = 0.484` ở `round3`, xấp xỉ `baseline` `0.487`). Lý do là số mẫu học của hai lớp này rất ít: `round0`–`round3` chỉ có tổng cộng 13 box `truck` (vòng 3 có 0 box `truck`) và 20 box `pedestrian` (vòng 3 có 0 box `pedestrian`), đồng thời `truck` dễ nhầm với `car` (van/pickup/SUV nhìn từ sau) còn `pedestrian` nhỏ và dễ bị che khuất.
- **Lỗi theo ID ảnh (trên `round3`):**
  - **Ví dụ bỏ sót (`FN`):** `d19_266.jpg` — model bỏ sót 3 box `pedestrian` đứng quanh cốp xe đang mở bên lề phải (`(253, 129, 319, 186)`, `(277, 145, 299, 189)`, `(327, 140, 338, 183)`) và 1 box `car` đỗ phía trước (`(236, 150, 263, 178)`). *Giả thuyết:* Các người đứng tụm sát nhau trong vùng bóng tối dưới tán cây, một người cúi vào cốp xe khiến dáng người bị che khuất và lẫn vào nền tối nên confidence không vượt ngưỡng phát hiện.
  - **Ví dụ nhận nhầm (`FP`):** `d19_253.jpg` — model nhận nhầm người đang đạp xe đạp ở mép phải là `pedestrian` (`conf = 0.594`, `(441, 122, 465, 187)`), trong khi theo guideline người ngồi trên xe đạp phải bỏ; đồng thời dự đoán xe tải thùng kín bên trái là `car` (`conf = 0.914`, `(171, 153, 228, 193)`) thay vì `truck`. *Giả thuyết:* Trọng số gốc COCO vốn gán mọi `person` (kể cả người đi xe đạp) và tập train 65 ảnh chưa có đủ phản ví dụ người đi xe đạp; còn xe thùng nhìn thẳng từ phía sau dễ bị nhầm sang `car` do thiếu mẫu `truck` ở các vòng sau.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh `round0` được rải đều theo thời gian và đoạn ghi nên phần lớn là cảnh đường thoáng, xe chạy bình thường. Ngược lại, ảnh model chọn ở `round1`–`round3` tập trung vào các tình huống biên gây phân vân: ảnh có rơ-moóc không thuộc lớp gán (`d19_246.jpg`, `d19_230.jpg`), nhiều xe đỗ che khuất nhau (`d19_019.jpg`), ánh sáng gắt/bóng râm đậm hoặc ảnh hoàn toàn không có dự đoán chắc chắn (`d19_057.jpg`). Ngoài ra số lượng box sửa/thêm giảm mạnh qua từng vòng (`14` thêm / `6` xóa ở `round1` → `7` thêm / `2` xóa ở `round2` → `1` thêm / `1` xóa ở `round3`), chứng tỏ pre-label của model ngày càng sát với quy ước gán nhãn.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Số lượng ground-truth của hai lớp thiểu số rất nhỏ (`truck`: 12 box, `pedestrian`: 13 box trên tổng 102 box), nên chỉ cần thay đổi 1–2 dự đoán đúng/sai là `AP50` của các lớp này dao động mạnh (ví dụ `AP50 truck` biến động `0.408` → `0.344` → `0.400` giữa các vòng). Bên cạnh đó, 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`) với điều kiện thời tiết ban ngày tương đối giống nhau, chưa đại diện cho ban đêm, mưa hoặc mật độ giao thông khác.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi đã hoàn thành đến hết **vòng 3 (`round3`, 65 ảnh train)** để kiểm chứng xu hướng cải thiện tối đa trong khung bài lab. Ở `round3`, pre-label gần như chính xác (`28/30` box giữ nguyên), `F1` và `Recall` ổn định quanh `0.794`, nhưng 15 ảnh model chọn ở `round3` lại không chứa thêm mẫu `truck` hay `pedestrian` nào (`0` box cho cả hai lớp).
  - Nếu có thêm 2 giờ, tôi sẽ: (1) ưu tiên bổ sung ảnh từ pool có `truck` và `pedestrian` (kết hợp lọc theo lớp hiếm / độ bất định theo từng lớp thay vì gộp chung cả ảnh); (2) bổ sung các trường hợp dễ nhầm như người đi xe đạp và xe buýt để giảm `FP`; và (3) giữ nguyên bộ test để thử giảm `freeze` hoặc tăng nhẹ `epochs` trong nhánh thí nghiệm riêng sau khi đủ dữ liệu cho hai lớp thiểu số.
