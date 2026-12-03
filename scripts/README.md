# Script triển khai

`train_yolo.py` chuẩn bị các tập dữ liệu, huấn luyện YOLO từ đầu và xuất trọng số, cấu hình cùng bảng kết quả. `prepare_ocr.py` tạo ảnh cắt và CSV để gán nhãn thủ công khi triển khai OCR.

Chạy các lệnh từ gốc `CuoiKy`. Lượt train mới mặc định ghi vào `results/yolo_scratch/`. Model đang dùng trong app nằm ở `models/yolo/best.pt`, với tham số dự đoán trong `models/yolo/config.json`. Log lượt train đã hoàn tất được giữ trong `results/yolo/` và có thể chứa đường dẫn workspace tại thời điểm huấn luyện.

## Chuẩn bị dữ liệu đọc biển

Chạy từ gốc repo. Script dùng khung nhãn gốc để đánh giá riêng bước đọc.

```powershell
python -m scripts.prepare_ocr --split train --limit 30
python -m scripts.prepare_ocr --split val --limit 30
python -m scripts.prepare_ocr --split val --method adaptive --limit 30
```

1. Mở `outputs/ocr_review/train_otsu/characters.csv` và đối chiếu từng file `glyph_path` với crop gốc. Điền `label` cho ký tự tách đúng. Để trống các vùng nhiễu, ký tự dính hoặc ký tự bị cắt mất nét.
2. Mở `outputs/ocr_review/val_otsu/plates.csv` và nhập chuỗi thật vào `plate_text` theo thứ tự đọc, đánh dấu `readable` cho biển đọc được. Hai bản val dùng cùng bộ ảnh để so sánh và lưu ảnh khoanh ứng viên trong `preview.png`. Ảnh ký tự rời và `characters.csv` chỉ được xuất cho train để tạo bộ mẫu.
3. `src.template_matching.load_train_templates` nạp mẫu đã duyệt từ CSV train. Sau đó có thể dùng `match_rows` và chọn ngưỡng từ tập val. Chỉ báo điểm đọc biển sau khi có chuỗi thật để đối chiếu.
