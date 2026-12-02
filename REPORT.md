# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: …
Link fork GitHub: …
Nơi train và thiết bị (CPU/GPU): …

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

Domain gap (điểm AP50): …

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | … | … | … | … |
| synth_only | … | … | … | … |

…

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

…

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

…
