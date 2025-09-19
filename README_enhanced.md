# Face Detection Attendance System - Phiên bản nâng cao

Đây là phiên bản nâng cao của hệ thống điểm danh bằng nhận diện khuôn mặt, với giao diện người dùng được cải thiện, thêm các tính năng đánh giá mô hình, và hỗ trợ kết hợp nhiều phương pháp nhận diện khuôn mặt.

## Tính năng chính

### 1. Nhận diện khuôn mặt với nhiều phương pháp
- **SFace (Deep Learning)**: Sử dụng mô hình SFace dựa trên mạng neural convolutional để trích xuất đặc trưng khuôn mặt.
- **K-Nearest Neighbors (KNN)**: Phương pháp học máy truyền thống dựa trên khoảng cách giữa các điểm dữ liệu.
- **Support Vector Machine (SVM)**: Phương pháp học máy truyền thống tìm siêu phẳng tối ưu để phân tách các lớp.
- **Ensemble**: Kết hợp KNN và SVM để tận dụng ưu điểm của cả hai phương pháp.

### 2. Quản lý nhân viên
- Đăng ký nhân viên mới với nhiều ảnh khuôn mặt
- Xem danh sách nhân viên đã đăng ký
- Huấn luyện mô hình với dữ liệu mới

### 3. Điểm danh
- Điểm danh bằng webcam với nhiều phương pháp nhận diện
- Tự động ghi nhận thời gian vào/ra
- Hiển thị kết quả điểm danh trực quan

### 4. Đánh giá mô hình
- So sánh hiệu suất giữa các phương pháp nhận diện
- Xem báo cáo đánh giá chi tiết (accuracy, precision, recall, F1-score)
- Xem ma trận nhầm lẫn (confusion matrix) trực quan

### 5. Giao diện người dùng nâng cao
- Thiết kế hiện đại, thân thiện với người dùng
- Hiệu ứng chuyển động mượt mà
- Tương thích với nhiều thiết bị (responsive)
- Thông báo trực quan, dễ hiểu

## Hướng dẫn sử dụng

### Cài đặt

1. Clone repository này về máy local
2. Cài đặt các thư viện cần thiết:
   ```
   pip install -r web/requirements.txt
   ```
3. Khởi động server:
   ```
   cd web
   python server.py
   ```
4. Mở trình duyệt và truy cập http://localhost:5000

### Đăng ký nhân viên mới

1. Truy cập trang "Đăng ký nhân viên"
2. Nhập tên nhân viên
3. Chụp ảnh khuôn mặt (tối thiểu 1 ảnh, tối đa 5 ảnh)
4. Chọn "Huấn luyện mô hình ML" nếu muốn huấn luyện lại mô hình ngay
5. Nhấn "Đăng ký" để hoàn tất

### Điểm danh

1. Truy cập trang "Điểm danh"
2. Chọn phương pháp nhận diện (SFace, KNN, SVM hoặc Ensemble)
3. Đứng trước webcam để hệ thống nhận diện khuôn mặt
4. Nhấn "Chụp ảnh" để thực hiện điểm danh
5. Kết quả điểm danh sẽ hiển thị sau khi xử lý

### Đánh giá mô hình

1. Truy cập trang "Đánh giá mô hình"
2. Xem tổng quan về hiệu suất của các mô hình
3. Chọn tab của mô hình cụ thể để xem chi tiết
4. Nhấn "Đánh giá tất cả" để đánh giá lại các mô hình

## Cấu trúc thư mục

```
├── attendance.py              # Xử lý điểm danh
├── capture_faces.py           # Xử lý đăng ký nhân viên
├── database_schema.sql        # Schema cơ sở dữ liệu
├── model_evaluation.py        # Đánh giá mô hình
├── ml_face_recognition.py     # Mô hình KNN và SVM
├── ensemble_face_recognition.py # Mô hình Ensemble
├── models/                    # Thư mục chứa mô hình pre-trained
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── evaluation_reports/        # Báo cáo đánh giá mô hình
├── web/                       # Giao diện web
│   ├── server.py              # Server Flask
│   ├── static/                # Tài nguyên tĩnh
│   │   ├── css/               # Style sheets
│   │   │   ├── style.css      # CSS cơ bản
│   │   │   └── enhanced.css   # CSS nâng cao
│   │   ├── js/                # JavaScript
│   │   │   ├── attendance.js  # JS cho trang điểm danh
│   │   │   ├── register.js    # JS cho trang đăng ký
│   │   │   ├── attendance_enhanced.js
│   │   │   ├── register_enhanced.js
│   │   │   ├── index_enhanced.js
│   │   │   └── evaluation_enhanced.js
│   │   └── evaluation_reports/ # Báo cáo đánh giá cho web
│   └── templates/             # Templates HTML
│       ├── index.html         # Trang chủ (phiên bản cũ)
│       ├── register.html      # Trang đăng ký (phiên bản cũ)
│       ├── attendance.html    # Trang điểm danh (phiên bản cũ)
│       ├── evaluation.html    # Trang đánh giá (phiên bản cũ)
│       ├── index_enhanced.html         # Trang chủ (phiên bản nâng cao)
│       ├── register_enhanced.html      # Trang đăng ký (phiên bản nâng cao)
│       ├── attendance_enhanced.html    # Trang điểm danh (phiên bản nâng cao)
│       └── evaluation_enhanced.html    # Trang đánh giá (phiên bản nâng cao)
```

## Công nghệ sử dụng

- **Backend**: Python, Flask
- **Computer Vision**: OpenCV, YuNet, SFace
- **Machine Learning**: scikit-learn, KNN, SVM
- **Frontend**: HTML, CSS, JavaScript, Chart.js
- **Database**: PostgreSQL

## Tính năng đang phát triển

- Quản lý nhân viên (xem, sửa, xóa)
- Xuất báo cáo điểm danh (PDF, Excel)
- Đồng bộ dữ liệu với hệ thống khác
- Tính năng nhận diện cảm xúc
- Giao diện quản trị (admin panel)

## Tác giả

- **Rinez**


