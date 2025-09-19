# Face Detection Attendance System

Hệ thống điểm danh nhân viên sử dụng nhận diện khuôn mặt tự động. Giải pháp này sử dụng OpenCV và mô hình AI để phát hiện và nhận dạng khuôn mặt, kết hợp với cơ sở dữ liệu PostgreSQL để lưu trữ thông tin nhân viên và dữ liệu điểm danh.

## Tính năng

- **Đăng ký nhân viên mới**: Chụp và lưu trữ khuôn mặt nhân viên vào cơ sở dữ liệu
- **Điểm danh tự động**: Nhận diện nhân viên thông qua camera và ghi lại thời gian điểm danh
- **Xuất báo cáo điểm danh**: Tạo file CSV chứa thông tin điểm danh
- **Giao diện trực quan**: Hiển thị thông tin nhận diện trực tiếp trên camera

## Cấu trúc thư mục

```
Face_Detection_Attendance/
├── models/                # Chứa các mô hình nhận diện khuôn mặt
│   ├── face_detection_yunet_2023mar.onnx    # Mô hình phát hiện khuôn mặt YuNet
│   └── face_recognition_sface_2021dec.onnx  # Mô hình nhận diện khuôn mặt SFace
├── employees/             # Thư mục lưu trữ hình ảnh nhân viên
├── output/                # Thư mục lưu trữ báo cáo điểm danh CSV
├── capture_faces.py       # Script đăng ký nhân viên mới
├── attendance.py          # Script điểm danh nhân viên
└── ReadMe.md              # Tài liệu hướng dẫn
```

## Yêu cầu hệ thống

- Python 3.8+
- OpenCV 4.5.4+ (hỗ trợ FaceDetectorYN)
- PostgreSQL Database
- Camera (webcam hoặc camera IP)

## Cài đặt

1. Clone repository hoặc tải về máy:
   ```
   git clone <repository-url>
   ```

2. Cài đặt các thư viện cần thiết:
   ```
   pip install opencv-python numpy psycopg2-binary pandas sqlalchemy
   ```

3. Tải mô hình YuNet và SFace và đặt vào thư mục `models/`:
   - [YuNet Face Detection Model](https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet)
   - [SFace Recognition Model](https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface)

4. Thiết lập kết nối PostgreSQL trong file `capture_faces.py` và `attendance.py` (CONNECTION_STRING)

## Sử dụng

### Đăng ký nhân viên mới

1. Chạy script đăng ký:
   ```
   python capture_faces.py
   ```

2. Nhập tên nhân viên khi được yêu cầu
3. Nhìn thẳng vào camera và nhấn phím 'T' để bắt đầu chụp
4. Hệ thống sẽ chụp 30 ảnh khuôn mặt và lưu vào cơ sở dữ liệu

### Điểm danh nhân viên

1. Chạy script điểm danh:
   ```
   python attendance.py
   ```

2. Nhìn thẳng vào camera, hệ thống sẽ cố gắng nhận diện nhân viên
3. Nhấn phím 'T' để bắt đầu quá trình chụp và điểm danh
4. Hệ thống sẽ chụp một loạt ảnh, xử lý nhận diện và ghi nhận điểm danh
5. Báo cáo điểm danh CSV sẽ được tạo tự động trong thư mục `output/`

## Cấu trúc Database

Hệ thống sử dụng hai bảng chính trong PostgreSQL:

1. **employees**: Lưu trữ thông tin nhân viên và vector khuôn mặt
   - id: ID nhân viên
   - name: Tên nhân viên
   - face_encoding: Vector đặc trưng khuôn mặt (bytea)
   - photo: Hình ảnh nhân viên (bytea)

2. **attendance**: Ghi nhận điểm danh
   - id: ID log điểm danh
   - employee_id: ID nhân viên (khóa ngoại)
   - date: Ngày điểm danh
   - time: Thời gian điểm danh

## Giải thích Chi Tiết về Thuật Toán và Mô Hình

### Quy Trình Nhận Diện Khuôn Mặt

Hệ thống nhận diện khuôn mặt hoạt động theo quy trình 2 bước:
1. **Phát hiện khuôn mặt** (Face Detection): Xác định vị trí khuôn mặt trong ảnh/video
2. **Nhận diện khuôn mặt** (Face Recognition): So sánh khuôn mặt được phát hiện với dữ liệu đã lưu

### Mô Hình YuNet (Face Detection)

YuNet là mô hình phát hiện khuôn mặt được phát triển bởi OpenCV, dựa trên kiến trúc CNN (Convolutional Neural Network).

**Đặc điểm chính:**
- Kiến trúc nhẹ, tối ưu cho thiết bị edge và mobile
- Phát hiện khuôn mặt theo thời gian thực
- Hỗ trợ phát hiện các đặc điểm khuôn mặt (landmark detection)
- Mô hình định dạng ONNX có thể chạy trên nhiều nền tảng khác nhau

**Thuật toán:**
- Sử dụng kiến trúc SSD (Single Shot MultiBox Detector) được điều chỉnh để tối ưu cho phát hiện khuôn mặt
- Dùng backbone là MobileNet đã được tinh chỉnh
- Áp dụng kỹ thuật "anchor boxes" để phát hiện khuôn mặt ở nhiều kích thước khác nhau
- Post-processing sử dụng thuật toán NMS (Non-Maximum Suppression) để loại bỏ các khung trùng lặp

**Các tham số quan trọng:**
- `inputSize`: Kích thước đầu vào (320x320) - ảnh hưởng đến tốc độ và độ chính xác
- `scoreThreshold`: 0.9 - ngưỡng để xác định một vùng có chứa khuôn mặt hay không
- `nmsThreshold`: 0.3 - ngưỡng để lọc các khung chồng chéo
- `topK`: 5000 - số lượng khuôn mặt tối đa có thể phát hiện

### Mô Hình SFace (Face Recognition)

SFace là mô hình nhận diện khuôn mặt do OpenCV phát triển, sử dụng phương pháp học biểu diễn (representation learning).

**Đặc điểm chính:**
- Tạo ra các vector đặc trưng khuôn mặt (face embeddings) có chiều dài 128
- Hiệu suất cao, cân bằng giữa độ chính xác và tốc độ
- Được huấn luyện trên tập dữ liệu lớn, đa dạng
- Hoạt động tốt trong điều kiện ánh sáng và góc nhìn thay đổi

**Thuật toán:**
- Sử dụng kiến trúc ArcFace (Additive Angular Margin Loss)
- Học cách biểu diễn khuôn mặt trong không gian Euclidean 
- Chuyển đổi khuôn mặt thành vector đặc trưng 128 chiều
- So sánh khoảng cách giữa các vector để xác định mức độ tương đồng

**Phương pháp so sánh:**
- Khoảng cách Euclidean giữa các vector được sử dụng để xác định mức độ giống nhau
- Ngưỡng khoảng cách (threshold) = 0.5 để xác định đây có phải cùng một người không
- Khoảng cách càng nhỏ thì càng có khả năng là cùng một người

### Quy Trình Làm Việc Của Hệ Thống

1. **Đăng ký nhân viên (capture_faces.py)**:
   - Chụp nhiều ảnh khuôn mặt nhân viên (30 ảnh)
   - YuNet phát hiện vị trí khuôn mặt trong mỗi ảnh
   - SFace tạo vector đặc trưng (embedding) cho mỗi khuôn mặt
   - Tính trung bình các vector để tạo thành vector đặc trưng cuối cùng
   - Lưu vector đặc trưng và thông tin nhân viên vào database

2. **Điểm danh (attendance.py)**:
   - Chụp nhiều ảnh khuôn mặt người cần điểm danh
   - YuNet phát hiện vị trí khuôn mặt
   - SFace tạo vector đặc trưng cho khuôn mặt đó
   - So sánh vector với dữ liệu trong database
   - Tìm nhân viên có khoảng cách nhỏ nhất và dưới ngưỡng 0.5
   - Khi quá 50% ảnh khớp với một nhân viên, ghi nhận điểm danh

### Ưu Điểm Của Thuật Toán

1. **Hiệu suất cao**: Mô hình nhẹ, chạy được trên CPU
2. **Độ chính xác**: Phương pháp embedding đảm bảo độ chính xác cao
3. **Khả năng chống giả mạo**: Sử dụng nhiều ảnh để xác thực tăng độ bảo mật
4. **Dễ triển khai**: Mô hình ONNX có thể triển khai trên nhiều nền tảng

## So Sánh Với Công Nghệ Face ID của Apple

Face ID trên iPhone sử dụng công nghệ nhận diện khuôn mặt tiên tiến hơn nhiều so với hệ thống hiện tại, với các đặc điểm chính:

### Công Nghệ TrueDepth Camera

Apple sử dụng hệ thống camera TrueDepth bao gồm:
- **Bộ phát điểm (Dot Projector)**: Chiếu hơn 30,000 điểm hồng ngoại không nhìn thấy lên khuôn mặt
- **Camera hồng ngoại (Infrared Camera)**: Đọc mẫu điểm để tạo bản đồ chiều sâu 3D
- **Đèn flood illuminator**: Chiếu sáng khuôn mặt để camera hồng ngoại có thể nhận diện ngay cả trong bóng tối

### Thuật Toán và Xử Lý

- **Mô hình 3D**: Thay vì sử dụng mô hình 2D như hệ thống của chúng ta, Face ID tạo mô hình 3D chi tiết của khuôn mặt
- **Neural Engine**: Sử dụng chip Neural Engine chuyên dụng để xử lý các thuật toán deep learning phức tạp
- **Lưu trữ cục bộ**: Các mô hình khuôn mặt được mã hóa và lưu trữ trong Secure Enclave, không bao giờ gửi lên server

### Tính Năng Bảo Mật Nâng Cao

- **Attention Awareness**: Đảm bảo người dùng đang nhìn vào thiết bị (mắt mở và chú ý)
- **Chống giả mạo**: Không thể đánh lừa bằng ảnh 2D hoặc mặt nạ thông thường
- **Khả năng thích nghi**: Tự động học và cập nhật mô hình khuôn mặt để thích nghi với sự thay đổi (râu, kính, tuổi tác)

## Giao Diện Web

Hệ thống cung cấp giao diện web thân thiện với người dùng, giúp dễ dàng thực hiện các chức năng đăng ký và điểm danh mà không cần sử dụng giao diện dòng lệnh.

### Cài Đặt Giao Diện Web

1. Cài đặt các thư viện bổ sung:
   ```
   pip install flask pillow
   ```

2. Chạy máy chủ web:
   ```
   cd d:\Face_Detection_Attendance\web
   python server.py
   ```

3. Truy cập giao diện web tại địa chỉ:
   ```
   http://localhost:5000
   ```

### Chức Năng Của Giao Diện Web

- **Trang chủ**: Cung cấp truy cập nhanh đến các chức năng chính
- **Đăng ký nhân viên**: Giao diện trực quan để thêm nhân viên mới
- **Điểm danh**: Thực hiện điểm danh và hiển thị kết quả ngay lập tức

### Hướng Dẫn Sử Dụng Giao Diện Web

#### Đăng Ký Nhân Viên Mới

1. Truy cập trang "Đăng Ký Nhân Viên" từ trang chủ
2. Nhập tên nhân viên
3. Nhấn "Bật Camera" và sau đó nhấn "Chụp Ảnh"
4. Làm theo hướng dẫn trên màn hình, di chuyển khuôn mặt theo chỉ dẫn:
   - Nhìn thẳng vào camera
   - Nghiêng đầu sang trái
   - Nghiêng đầu sang phải
   - Ngẩng đầu lên
   - Cúi đầu xuống
5. Sau khi hoàn tất chụp, nhấn "Đăng Ký" để lưu thông tin

#### Điểm Danh

1. Truy cập trang "Điểm Danh" từ trang chủ
2. Nhấn "Bật Camera"
3. Nhìn thẳng vào camera và nhấn "Điểm Danh"
4. Hệ thống sẽ tự động chụp ảnh, nhận diện và hiển thị kết quả

### Ưu Điểm Của Giao Diện Web

- **Thân thiện người dùng**: Dễ sử dụng, không yêu cầu kiến thức lập trình
- **Trực quan**: Hiển thị hướng dẫn rõ ràng và kết quả ngay lập tức
- **Đa nền tảng**: Hoạt động trên bất kỳ thiết bị nào có trình duyệt web với camera
- **Hướng dẫn tương tác**: Gợi ý người dùng di chuyển khuôn mặt để tạo dữ liệu đa dạng
- **Phản hồi thời gian thực**: Hiển thị tiến trình và trạng thái xử lý

### Yêu Cầu Hệ Thống Cho Web

- Trình duyệt web hiện đại (Chrome, Firefox, Edge) với hỗ trợ JavaScript và WebRTC
- Kết nối mạng đến máy chủ web
- Camera hoạt động và được cấp quyền truy cập

## Xử lý sự cố

1. **Mô hình không tải được**
   - Kiểm tra đường dẫn tới file mô hình
   - Đảm bảo bạn đang sử dụng phiên bản OpenCV 4.5.4 trở lên

2. **Camera không hoạt động**
   - Kiểm tra kết nối camera
   - Thay đổi camera_url trong code (thường 0 cho webcam tích hợp)

3. **Lỗi kết nối database**
   - Kiểm tra connection string
   - Đảm bảo PostgreSQL server đang chạy
   - Tường lửa cho phép kết nối tới PostgreSQL

4. **Nhận diện khuôn mặt không chính xác**
   - Đảm bảo ánh sáng đầy đủ khi chụp ảnh
   - Đảm bảo khuôn mặt nhìn thẳng vào camera
   - Tăng số lượng ảnh điểm danh để cải thiện độ chính xác

## Giấy phép

Project này được phân phối dưới giấy phép MIT.
