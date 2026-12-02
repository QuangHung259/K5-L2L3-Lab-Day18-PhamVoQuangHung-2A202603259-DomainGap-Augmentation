# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603259
Link fork GitHub: https://github.com/QuangHung259/K5-L2L3-Lab-Day18-PhamVoQuangHung-2A202603259-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả sau khi chạy `python scripts/lab.py labels` và soát lại hai ảnh tổng hợp `results/test_labels.jpg`, `results/train_labels.jpg`:

| Tập dữ liệu | Tổng `car` | Tổng `person` | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| `test_real` (24 ảnh) | 101 | 21 | 118 | 4 | 0 | 21 |
| `real_train` (30 ảnh) | 132 | 14 | 138 | 3 | 5 | 36 |

**Các lỗi gán nhãn sẵn thường gặp:** Nhãn YOLO26x gán sẵn gặp nhiều lỗi dương tính giả như nhận nhầm phần nắp ca-pô xe gắn camera ở mép dưới ảnh thành `car` (xuất hiện nhiều trong `real_train`, ví dụ `r058`, `r069`) hoặc nhận nhầm biển báo ven đường thành `car` (`r031`). Ngoài ra, model vẫn gán `person` cho người đi xe đạp (`r031`), gán `car` cho xe buýt/shuttle ở mép ảnh (`r028`), bỏ sót người đi bộ đứng sát nhau khi sang đường (`r058` cần thêm 2 box `person`), và một số khung xe chưa ôm sát phần nhìn thấy nên phải chỉnh lại (`r020`, `r069`).

**Trường hợp khó quyết định:** Ở ảnh `r029`, có một người đang ngồi trên xe đạp nhưng dừng ngay bên vỉa hè (chân chống xuống đất), nằm giữa ranh giới người đứng và người đi xe đạp; để nhất quán với quy tắc loại bỏ người đi xe đạp/xe máy, tôi quyết định xóa box `person` này. Ở ảnh `r028`, hàng xe đỗ ngược sáng trong bóng râm chồng lấn nhau nhiều cùng một xe shuttle bị khuất ở rìa trái cũng gây khó xác định ranh giới phần nhìn thấy, nên đã loại bỏ box xe shuttle và các box chồng nhiễu/quá nhỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 40.4 | 63.2 | 17.5 | 87.8 |
| synth_only | 32.3 | 40.6 | 24.0 | 95.5 |

Mô hình `synth_only` đạt AP50 rất cao trên ảnh mô phỏng (**95.5**) nhưng giảm mạnh xuống chỉ còn **32.3** trên ảnh thật (Recall chỉ đạt 27.0%), tạo ra domain gap tới **63.2 điểm AP50**. So với `real_only` (40.4), `synth_only` kém hơn nhiều ở lớp `car` (40.6 so với 63.2) nhưng lại nhỉnh hơn ở lớp `person` (24.0 so với 17.5) vì tập `real_train` chỉ có 14 nhãn `person`. Khi mở `results/synth_only_misses.jpg`, có thể thấy ở ảnh **`r028`**, mô hình bỏ sót toàn bộ **13/13** vật thể (khung đỏ), đáng chú ý nhất là chiếc xe bán tải màu trắng rất lớn ở góc phải gần camera cùng dãy xe đỗ san sát và 3 người đi bộ trong vùng bóng râm; tương tự ở **`r011`**, mô hình bỏ sót chiếc xe tải trắng Penske và nhiều xe/người ở xa (7/8 vật thể). Sự chênh lệch này xuất phát từ khác biệt rõ rệt giữa hai miền dữ liệu khi đối chiếu `results/synth_only_batch.jpg` với `results/test_labels.jpg`: ảnh mô phỏng từ CARLA thường có đường phố trống trải, ít vật thể (chỉ 1–2 xe hoặc 1 người đi bộ cạnh xe buýt CARLA), ánh sáng ban đêm/sương mù hoặc mặt đường ướt bóng theo bề mặt 3D mịn, ít bị che khuất; ngược lại, ảnh thật chủ yếu chụp ban ngày với độ tương phản ánh sáng mạnh (nắng gắt xen bóng cây tối như `r028`), mật độ xe đỗ dày đặc, nhiều vật thể bị che khuất một phần hoặc cắt sát mép ảnh, kèm lóa kính lái và nắp ca-pô xe gắn camera.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong cả 4 thử nghiệm (`thu1` đến `thu4`), tôi giữ cố định `real: 1` (30 ảnh thật), `iterations: 400`, `imgsz: 480`, `freeze: 10` và `seed: 0`, đồng thời không áp dụng bộ lọc thời tiết (`night`, `rain`, `fog`), không đặt ngưỡng `min_car`/`min_person` hay danh sách loại `exclude` — ảnh mô phỏng được lấy trực tiếp từ 448 ảnh trong `data/synth.csv` theo hai mức số lượng là **200 ảnh** (`thu1`) và **100 ảnh** (`thu2`–`thu4`).

- **Lượt 1 (`thu1` — 30 thật + 200 synth, không augmentation):**
  - *Giả thuyết:* Bổ sung thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ tăng mạnh số mẫu huấn luyện (đặc biệt là `person`), giúp mô hình nhận diện tốt hơn trên ảnh thật so với `real_only`.
  - *Thay đổi:* Từ `real_only`, đặt `synth.count = 200`, chưa bật augmentation.
  - *Kết quả:* AP50 thật tăng rõ rệt từ **40.4 → 52.0** (+11.6), trong đó `car` tăng 63.2 → 71.6, `person` tăng gần gấp đôi 17.5 → 32.4, Recall đạt 56.6 và Precision đạt 77.5.
  - *Quyết định tiếp theo:* Trộn ảnh mô phỏng rất hiệu quả, nhưng tỷ lệ ảnh mô phỏng đang gấp gần 7 lần ảnh thật (200 so với 30); cần thử giảm `synth.count` xuống 100 để kiểm tra xem tăng tỷ trọng ảnh thật có giúp AP50 tăng thêm hay không.

- **Lượt 2 (`thu2` — 30 thật + 100 synth, không augmentation):**
  - *Giả thuyết:* Giảm số ảnh mô phỏng từ 200 xuống 100 sẽ giảm sự áp đảo của miền mô phỏng trong mỗi epoch và cải thiện độ chính xác trên ảnh thật.
  - *Thay đổi:* Từ `thu1`, chỉ đổi `synth.count` từ `200` xuống `100`.
  - *Kết quả:* AP50 thật giảm từ **52.0 → 48.2** (-3.8); `car` giảm nhẹ 71.6 → 69.8 còn `person` giảm đáng kể 32.4 → 26.7 (trong khi AP50 synth đạt 100.0). Giảm một nửa lượng ảnh mô phỏng làm giảm sự đa dạng mẫu người đi bộ vốn rất thiếu ở tập thật.
  - *Quyết định tiếp theo:* Giữ nguyên cấu hình dữ liệu của `thu2` (30 thật + 100 synth) làm mốc để đo riêng tác động của augmentation đơn giản rồi đến augmentation nâng cao, mỗi lượt chỉ đổi một yếu tố.

- **Lượt 3 (`thu3` — 30 thật + 100 synth + `fliplr: 0.5`, augmentation đơn giản):**
  - *Giả thuyết:* Bật riêng lật ngang (`fliplr: 0.5`) giúp mô hình học thêm biến thể hướng trái/phải của xe và người đi bộ mà không làm méo hình, kỳ vọng cải thiện AP50 trên ảnh thật so với `thu2`.
  - *Thay đổi:* Từ `thu2`, chỉ bật `augment.fliplr = 0.5`.
  - *Kết quả:* AP50 thật tăng từ **48.2 → 49.8** (+1.6). Cụ thể, `person` tăng mạnh từ **26.7 → 34.0** (+7.3), nhưng `car` lại giảm từ **69.8 → 65.6** (-4.2) và Precision giảm từ 76.4 xuống 71.7. Kiểm tra `results/thu3_batch.jpg` cho thấy các ảnh bị lật ngang (dễ nhận ra qua dòng chữ `CARLA` ngược gương trên xe buýt ở `train-s-01-0056.jpg` và `train-s-01-0030.jpg`) vẫn giữ chất lượng hình ảnh rõ nét, các khung `car` và `person` khớp chính xác với vị trí vật thể, không bị lệch nhãn.
  - *Quyết định tiếp theo:* Lật ngang giúp nhiều cho `person` nhưng làm giảm `car`; cần quay lại mốc `thu2` và thử riêng augmentation nâng cao (`mosaic`) để đưa nhiều vật nhỏ và bối cảnh cắt ghép vào từng ảnh train.

- **Lượt 4 (`thu4` — 30 thật + 100 synth + `mosaic: 1.0`, augmentation nâng cao):**
  - *Giả thuyết:* Bật `mosaic: 1.0` ghép 4 ảnh vào một khung hình giúp mô hình thấy nhiều vật nhỏ, vật bị che khuất một phần và pha trộn trực tiếp mảng ảnh thật với ảnh mô phỏng trong cùng một mẫu, kỳ vọng cải thiện cả `car` lẫn `person`.
  - *Thay đổi:* Từ `thu2`, chỉ bật `augment.mosaic = 1.0`.
  - *Kết quả:* Đạt kết quả cao nhất với AP50 thật **56.0** (+7.8 so với `thu2` và +4.0 so với `thu1`), cải thiện đồng đều cả hai lớp: `car` lên **74.1** (+4.3 so với `thu2`) và `person` lên **37.9** (+11.2 so với `thu2`). Kiểm tra `results/thu4_batch.jpg` cho thấy ảnh sau ghép `mosaic` kết hợp trực tiếp ảnh thật (`r046.jpg`) với ảnh mô phỏng (`train-s-03-0009.jpg`, `train-s-01-0030.jpg`, `train-s-01-0065.jpg`); đa số box vẫn ôm đúng phần vật thể nhìn thấy, chỉ có vài box sát biên cắt (như mép trên ở ô `train-s-03-0009.jpg` và `val-s-02-0004.jpg`) bị cắt còn mẩu rất nhỏ. Dù có chút nhiễu ở biên ghép, hiệu quả tăng đa dạng kích thước và bối cảnh vẫn rất rõ rệt.
  - *Quyết định tiếp theo:* Chọn `thu4` làm cấu hình cuối cùng vì đạt AP50 cao nhất trên cả hai lớp.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 40.4 | 63.2 | 17.5 | 53.3 | 70.7 | 87.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.3 | 40.6 | 24.0 | 27.0 | 78.6 | 95.5 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 56.0 | 74.1 | 37.9 | 54.1 | 74.2 | 99.7 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.0 | 71.6 | 32.4 | 56.6 | 77.5 | 99.7 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 49.8 | 65.6 | 34.0 | 54.1 | 71.7 | 97.7 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.2 | 69.8 | 26.7 | 55.7 | 76.4 | 100.0 |

Cấu hình được chọn là **`thu4`** (`real: 1`, `synth.count: 100`, `augment: {"mosaic": 1.0}`, `iterations: 400`, `imgsz: 480`, `freeze: 10`), đạt **AP50 thật = 56.0** (`car`: 74.1, `person`: 37.9). So với baseline `real_only` (40.4), `thu4` cải thiện **+15.6 điểm AP50** trên ảnh thật (tăng +10.9 ở `car` và +20.4 ở `person`), đồng thời vượt `synth_only` (32.3) tới **+23.7 điểm AP50**, cho thấy việc trộn dữ liệu mô phỏng kết hợp `mosaic` giúp giảm đáng kể domain gap khi tập ảnh thật có quy mô nhỏ. Tuy nhiên, kết luận này vẫn có giới hạn quan trọng: toàn bộ quá trình so sánh và chọn cấu hình đều thực hiện trên cùng một tập **`test_real` chỉ gồm 24 ảnh thật** (101 `car`, 21 `person`), đồng thời mỗi cấu hình mới chạy **một seed duy nhất (`seed=0`)**. Việc chọn mô hình trực tiếp trên tập đánh giá nhỏ rất dễ gây sai lệch chọn lọc (quá khớp vào 24 ảnh test) và nhạy với ngẫu nhiên của seed (vốn ảnh hưởng cả thứ tự batch lẫn nhóm 100–200 ảnh mô phỏng được lấy mẫu), nên mức cải thiện thực tế cần được kiểm chứng thêm trên nhiều seed và một tập kiểm tra độc lập.
