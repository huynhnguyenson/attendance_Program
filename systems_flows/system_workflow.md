# Quy Trình Làm Việc Của Hệ Thống

## Sơ đồ tổng quan hệ thống

```mermaid
flowchart TB
    subgraph Phần_cứng
        camera[Camera]
    end
    
    subgraph Phần_mềm
        capture[capture_faces.py]
        attendance[attendance.py]
        subgraph Mô_hình_AI
            yunet[YuNet\nPhát hiện khuôn mặt]
            sface[SFace\nNhận diện khuôn mặt]
        end
    end
    
    subgraph Database
        employees[(Nhân viên)]
        attendance_logs[(Điểm danh)]
    end
    
    subgraph Đầu_ra
        csv[Báo cáo CSV]
        display[Hiển thị realtime]
    end
    
    camera -->|Hình ảnh| capture
    camera -->|Hình ảnh| attendance
    
    capture -->|Phát hiện| yunet
    attendance -->|Phát hiện| yunet
    
    yunet -->|Khuôn mặt| sface
    
    sface -->|Vector đặc trưng| capture
    sface -->|Vector đặc trưng| attendance
    
    capture -->|Lưu thông tin| employees
    attendance -->|Truy vấn| employees
    attendance -->|Ghi nhận| attendance_logs
    
    attendance_logs -->|Xuất| csv
    attendance -->|Hiển thị| display
```

## Quy trình đăng ký nhân viên mới (capture_faces.py)

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant Capture as capture_faces.py
    participant Camera as Camera
    participant YuNet as YuNet Detector
    participant SFace as SFace Recognition
    participant DB as Database
    
    User->>Capture: Chạy chương trình
    Capture->>User: Yêu cầu nhập tên
    User->>Capture: Nhập tên nhân viên
    
    Capture->>Camera: Mở camera
    Camera->>Capture: Stream video
    
    loop Hiển thị video
        Capture->>YuNet: Phát hiện khuôn mặt
        YuNet->>Capture: Vị trí khuôn mặt
        Capture->>Camera: Hiển thị khung khuôn mặt
    end
    
    User->>Capture: Nhấn phím 'T'
    
    loop Chụp 30 ảnh
        Capture->>Camera: Chụp ảnh
        Camera->>Capture: Khung hình
        Capture->>YuNet: Phát hiện khuôn mặt
        YuNet->>Capture: Vị trí khuôn mặt
        Capture->>Capture: Lưu ảnh
    end
    
    loop Xử lý mỗi ảnh
        Capture->>YuNet: Phát hiện khuôn mặt
        YuNet->>Capture: Vị trí khuôn mặt
        Capture->>Capture: Cắt và resize khuôn mặt
        Capture->>SFace: Tạo embedding
        SFace->>Capture: Vector 128 chiều
    end
    
    Capture->>Capture: Tính trung bình embeddings
    Capture->>DB: Lưu tên, ảnh và embedding
    DB->>Capture: Xác nhận
    Capture->>User: Thông báo hoàn tất
```

## Quy trình điểm danh (attendance.py)

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant Attend as attendance.py
    participant Camera as Camera
    participant YuNet as YuNet Detector
    participant SFace as SFace Recognition
    participant DB as Database
    participant Output as CSV Export
    
    Attend->>DB: Tải thông tin nhân viên
    DB->>Attend: Dữ liệu nhân viên
    
    Attend->>Camera: Mở camera
    Camera->>Attend: Stream video
    
    loop Hiển thị video
        Attend->>YuNet: Phát hiện khuôn mặt
        YuNet->>Attend: Vị trí khuôn mặt
        
        opt Có khuôn mặt
            Attend->>SFace: Tạo embedding
            SFace->>Attend: Vector 128 chiều
            Attend->>Attend: So sánh với dữ liệu
            Attend->>Camera: Hiển thị tên nếu khớp
        end
    end
    
    User->>Attend: Nhấn phím 'T'
    
    loop Chụp 30 ảnh
        Attend->>Camera: Chụp ảnh
        Camera->>Attend: Khung hình
        Attend->>YuNet: Phát hiện khuôn mặt
        YuNet->>Attend: Vị trí khuôn mặt
        Attend->>Attend: Lưu ảnh tạm
    end
    
    loop Xử lý mỗi ảnh
        Attend->>YuNet: Phát hiện khuôn mặt
        YuNet->>Attend: Vị trí khuôn mặt
        Attend->>Attend: Cắt và resize khuôn mặt
        Attend->>SFace: Tạo embedding
        SFace->>Attend: Vector 128 chiều
        Attend->>Attend: So sánh với database
    end
    
    alt Nhận diện thành công
        Attend->>DB: Ghi log điểm danh
        DB->>Attend: Xác nhận
        Attend->>User: Thông báo thành công
    else Nhận diện thất bại
        Attend->>User: Thông báo thất bại
    end
    
    Attend->>Output: Tạo báo cáo CSV
    Output->>Attend: Hoàn tất xuất báo cáo
    Attend->>User: Thông báo hoàn tất
```

## Chi tiết xử lý nhận diện khuôn mặt

```mermaid
flowchart TD
    %% Định nghĩa node kết thúc trước
    end_node[Kết thúc]
    
    subgraph Phát_hiện_khuôn_mặt
        img[Ảnh đầu vào] --> resize[Resize ảnh]
        resize --> yunet[YuNet Detector]
        yunet --> detect{Có khuôn mặt?}
        
        detect -->|Có| extract[Trích xuất khuôn mặt]
        detect -->|Không| fail[Không tìm thấy]
    end
    
    subgraph Tạo_vector_đặc_trưng
        extract --> norm[Chuẩn hóa ảnh\n112x112px]
        norm --> preprocess[Tiền xử lý\nBlob]
        preprocess --> sface[SFace Model]
        sface --> embedding[Vector 128 chiều]
    end
    
    subgraph So_sánh_nhận_diện
        embedding --> compare[Tính khoảng cách\nvới database]
        compare --> best[Tìm khoảng cách\nnhỏ nhất]
        best --> threshold{Nhỏ hơn 0.5?}
        
        threshold -->|Có| match[Khớp với nhân viên]
        threshold -->|Không| unknown[Không nhận diện được]
    end
    
    %% Kết nối các node kết thúc với node kết thúc chính
    fail --> end_node
    unknown --> end_node
    match --> end_node
```

## Quy trình lưu trữ và quản lý dữ liệu

```mermaid
erDiagram
    EMPLOYEES ||--o{ ATTENDANCE : "được ghi nhận"
    
    EMPLOYEES {
        int id PK
        string name
        bytea face_encoding
        bytea photo
    }
    
    ATTENDANCE {
        int id PK
        int employee_id FK
        date date
        timestamp time
    }
    
    EMPLOYEES ||--o{ FACE-EMBEDDINGS : "được biểu diễn bởi"
    
    FACE-EMBEDDINGS {
        int id
        int employee_id FK
        float[] vector "128 chiều"
    }
```
