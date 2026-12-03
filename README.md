# Nhận diện biển số xe cho bãi gửi xe

Đồ án cuối kỳ môn Xử lý ảnh tại PTIT. Mục tiêu là phát hiện và đọc biển số từ ảnh chụp tại cổng, sau đó ghi nhận lượt xe vào hoặc ra khi người dùng xác nhận.

## Tiến độ

Repo hiện có [kế hoạch triển khai](docs/KE_HOACH_DU_AN.md), [notebook khám phá dữ liệu](notebooks/kham-pha-dataset.ipynb), [tóm tắt EDA](results/eda/report_vi.md) và giao diện YOLO để tìm vùng biển số. OCR và ghi lượt xe là các bước bàn giao tiếp theo.

## Cấu trúc và chạy giao diện

```text
app.py                    Giao diện ảnh và video
models/yolo/              best.pt và config.json dùng cho app
src/yolo_detector.py      Nạp YOLO và dự đoán khung
src/video.py              Đọc video và lấy mẫu khung
src/                      HOG/SVM và các phép xử lý ảnh
notebooks/                EDA và thí nghiệm Sobel, HOG, SVM
scripts/                  Huấn luyện YOLO và chuẩn bị dữ liệu OCR
results/yolo/             Log và metric YOLO đã đo
results/svm/              Cấu hình, trọng số và metric SVM cục bộ
results/eda/              Báo cáo và bằng chứng chất lượng dữ liệu
docs/                     Kế hoạch dự án
outputs/                  Dữ liệu tạm và môi trường chạy cục bộ
```

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Chọn **Ảnh xe** để tải ảnh lên. Nếu thư mục dataset nằm cạnh `app.py` trong `CuoiKy`, có thể bấm **Thử ảnh mẫu**. Giao diện dùng YOLO trên CPU để hiển thị vị trí và ảnh cắt của mỗi biển.

Chọn **Video** để tải clip xe ra vào, rồi bấm **Bắt đầu nhận diện**. App cập nhật khung có đánh dấu biển ngay khi xử lý. Mặc định AI phân tích khoảng 3 khung hình trên mỗi giây video để chạy nhẹ hơn trên CPU. Chọn **Mọi khung hình** nếu cần kiểm tra từng khung. Tốc độ xem trước phụ thuộc vào tốc độ xử lý của máy.

Đầu vào cho OCR là ảnh cắt từ các khung `result.boxes.xyxy` trong `app.py`. Dataset có nhãn khung, nên cần bổ sung chuỗi biển đúng để chấm OCR. Script chuẩn bị mẫu và số liệu tham khảo nằm trong [hướng dẫn scripts](scripts/README.md).

## Pipeline dự kiến

1. **Phát hiện vùng biển.** App dùng YOLOv8n huấn luyện từ đầu để trả về khung và điểm confidence. Các notebook Sobel, Canny, HOG và SVM cung cấp mốc so sánh theo các phương pháp xử lý ảnh đã học.
2. **Đọc ký tự.** Cắt biển, hiệu chỉnh góc nếu xác định được, nhị phân hóa Otsu, tách dòng và so khớp ký tự với mẫu tự tạo từ tập train.
3. **Ghi nhận xe.** Cho phép xác nhận hoặc sửa biển đã đọc rồi lưu lượt vào/ra trong SQLite.

YOLO được huấn luyện từ trọng số ngẫu nhiên. Tập val dùng để chọn tham số và tập test dùng để chấm cuối kỳ. OCR và lưu lượt xe đang chờ triển khai theo kế hoạch.

## Huấn luyện bộ phát hiện

Cài thư viện huấn luyện và notebook bằng lệnh sau. Huấn luyện YOLO cần môi trường PyTorch CUDA hoạt động với GPU NVIDIA.

```powershell
python -m pip install -r requirements-train.txt
```


Mở [optimize-svm-detector.ipynb](notebooks/optimize-svm-detector.ipynb) với kernel có `numpy`, `opencv-python` và `scikit-learn`, sau đó chạy toàn bộ cell. Notebook chạy trên CPU và học từ ảnh cùng nhãn khung sẵn có. Có thể đặt `SMOKE_RUN = True` để thử nhanh trên một mẫu nhỏ.

Notebook kết hợp Sobel, Canny và black-hat hình thái với nhiều kích thước kernel. SVM chấm điểm ứng viên trước khi khử khung trùng. Kết quả lưu riêng trong `results/svm/svm_optimized/`, gồm cấu hình, trọng số và các bảng `validation.csv`, `test.csv`. Giữ `detector_config.json` và `svm_weights.npz` cùng thư mục để lớp `src.detector.PlateDetector` nạp mô hình.

[train-svm-detector.ipynb](notebooks/train-svm-detector.ipynb) tái lập phiên bản Sobel + HOG + SVM ban đầu. Nếu đã chạy notebook này, `test.csv` của bản tối ưu sẽ có thêm kết quả đối chiếu trên cùng ảnh.

Trên 837 ảnh test tại IoU ≥ 0,5, bản tối ưu đạt precision 82,15%, recall 64,03% và F1 71,97%. Bản Sobel + HOG + SVM ban đầu đạt lần lượt 87,18%, 44,10% và 58,57%. Các số này đánh giá vị trí biển số.

Chạy [refine-svm-detector.ipynb](notebooks/refine-svm-detector.ipynb) sau notebook tối ưu để huấn luyện hồi quy vị trí và kích thước từ nhãn `train`. Mô hình lưu trong `results/svm/svm_refined/` và đạt precision 88,72%, recall 69,58% và F1 77,99% trên cùng tập test. `PlateDetector` nạp mô hình từ `results/svm/svm_refined/detector_config.json`.

Để thử YOLOv8n trên GPU NVIDIA, dùng môi trường có PyTorch CUDA, `ultralytics==8.3.235` và chạy từ gốc repo. Script khởi tạo từ YAML, huấn luyện từ trọng số ngẫu nhiên và chấm trên cùng các tập với SVM.

```powershell
python -m scripts.train_yolo --epochs 20
```

Kết quả ghi vào `results/yolo_scratch/`. Điều chỉnh `--batch` nếu thiếu bộ nhớ GPU. Dùng `--output` khác cho lần chạy mới. Để dùng lượt train mới trong app, chép checkpoint tốt nhất sang `models/yolo/best.pt` và cập nhật `models/yolo/config.json` theo cấu hình đã đánh giá.

Lượt thử 12 epoch chạy trên RTX 5060 Laptop 8 GB, dùng ảnh 640 px và batch 12. Ngưỡng confidence 0,43 được chọn trên val. Trên 837 ảnh test tại IoU ≥ 0,5, lượt này đạt precision 99,41%, recall 98,58% và F1 98,99%. Checkpoint dùng để dự đoán nằm ở `models/yolo/best.pt`, cấu hình ở `models/yolo/config.json` và bằng chứng kết quả ở `results/yolo/`.

## Dữ liệu

Tải [Vietnamese License Plate Detection](https://www.kaggle.com/datasets/miahuynh04/vietnamese-license-plate-detection). Để chạy notebook cục bộ, đặt thư mục `License Plate Detection Dataset` cạnh README rồi đặt `ROOT_OVERRIDE` thành đường dẫn tới thư mục này. Khi chạy trên Kaggle, gắn dataset vào notebook và chạy toàn bộ cell. Bộ ảnh gốc và các file EDA dung lượng lớn được giữ ngoài Git. Các liên kết bài giảng trong kế hoạch trỏ tới thư mục `Materials` của workspace môn học.
