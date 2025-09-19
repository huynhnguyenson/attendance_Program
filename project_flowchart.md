# Sơ Đồ Luồng Hệ Thống Điểm Danh Nhận Diện Khuôn Mặt

```mermaid
flowchart TD
    %% Điểm bắt đầu hệ thống
    start([Khởi Động Hệ Thống]) --> choice{Chọn Chức Năng}
    choice -->|"Đăng Ký<br>Nhân Viên"| reg_flow
    choice -->|"Chấm<br>Công"| att_flow
    
    %% Luồng đăng ký
    subgraph reg_flow[Quy Trình Đăng Ký Nhân Viên]
        direction TB
        reg_start([Bắt Đầu Đăng Ký]) --> reg_form[Mở Form Đăng Ký]
        reg_form --> reg_name[Nhập Tên Nhân Viên]
        reg_name --> reg_cam[Kích Hoạt Camera]
        reg_cam --> reg_pos1[Vị Trí 1:<br>Nhìn Thẳng]
        reg_pos1 --> reg_cap1[Chụp 6 Ảnh]
        reg_cap1 --> reg_pos2[Vị Trí 2:<br>Nghiêng Trái]
        reg_pos2 --> reg_cap2[Chụp 6 Ảnh]
        reg_cap2 --> reg_pos3[Vị Trí 3:<br>Nghiêng Phải]
        reg_pos3 --> reg_cap3[Chụp 6 Ảnh]
        reg_cap3 --> reg_pos4[Vị Trí 4:<br>Ngẩng Lên]
        reg_pos4 --> reg_cap4[Chụp 6 Ảnh]
        reg_cap4 --> reg_pos5[Vị Trí 5:<br>Cúi Xuống]
        reg_pos5 --> reg_cap5[Chụp 6 Ảnh]
        reg_cap5 --> reg_process[Xử Lý Ảnh]
    end
    
    %% Luồng chấm công
    subgraph att_flow[Quy Trình Chấm Công]
        direction TB
        att_start([Bắt Đầu Chấm Công]) --> att_page[Mở Trang Chấm Công]
        att_page --> att_cam[Kích Hoạt Camera]
        att_cam --> att_detect[Nhận Diện Khuôn Mặt]
        att_detect --> att_decision{Tìm Thấy<br>Khuôn Mặt?}
        att_decision -->|Không| att_retry[Thử Lại]
        att_retry --> att_detect
        att_decision -->|Có| att_capture[Chụp<br>Nhiều Ảnh]
        att_capture --> att_process[Xử Lý Ảnh]
    end
    
    %% Thành phần xử lý khuôn mặt dùng chung
    subgraph face_proc[Xử Lý Khuôn Mặt]
        direction TB
        proc_start([Bắt Đầu Xử Lý]) --> set_size[Đặt Kích Thước Đầu Vào]
        set_size --> yunet[YuNet Phát Hiện Khuôn Mặt]
        yunet --> face_found{Tìm Thấy<br>Khuôn Mặt?}
        face_found -->|Không| skip[Bỏ Qua Khung Hình]
        face_found -->|Có| crop[Cắt Vùng Khuôn Mặt]
        crop --> resize[Chỉnh Kích Thước 112x112]
        resize --> normalize[Chuẩn Hóa Giá Trị Pixel]
        normalize --> create_blob[Tạo Blob]
        create_blob --> sface[SFace Nhận Diện]
        sface --> get_vector[Tạo Vector 128 Chiều]
    end
    
    %% Thao tác với cơ sở dữ liệu
    subgraph db_ops[Thao Tác Cơ Sở Dữ Liệu]
        direction TB
        db_start([Thao Tác CSDL]) --> db_choice{Loại Thao Tác}
        db_choice -->|Lưu Nhân<br>Viên Mới| store[Lưu Dữ Liệu Nhân Viên]
        db_choice -->|Tìm<br>Nhân Viên| find[Tìm Kiếm]
        db_choice -->|Ghi Nhận<br>Chấm Công| log_att[Lưu Thông Tin Chấm Công]
        
        find --> match{Tìm Thấy?}
        match -->|Có| log_att
        match -->|Không| no_match[Không Nhận Diện Được]
        
        log_att --> report[Tạo Báo Cáo]
    end
    
    %% Kết nối các luồng
    reg_process --> face_proc
    att_process --> face_proc
    
    get_vector --> db_ops
    
    store --> complete1([Hoàn Thành])
    no_match --> complete2([Không Tìm Thấy])
    report --> complete3([Hoàn Thành])
```
## Biểu Đồ Tuần Tự (Sequence Diagram)

```mermaid
sequenceDiagram
    actor NguoiDung as Người Dùng
    participant GiaoDien as Giao Diện Web
    participant Camera as Camera
    participant YuNet as YuNet Detector
    participant SFace as SFace Recognition
    participant CSDL as Cơ Sở Dữ Liệu
    participant CSV as Báo Cáo CSV
    
    %% Luồng chung - bắt đầu hệ thống
    NguoiDung->>GiaoDien: Truy cập hệ thống
    GiaoDien->>NguoiDung: Hiển thị tùy chọn
    
    %% Rẽ nhánh tùy theo lựa chọn
    alt Đăng ký nhân viên mới
        NguoiDung->>GiaoDien: Chọn "Đăng Ký Nhân Viên"
        GiaoDien->>NguoiDung: Hiển thị form đăng ký
        NguoiDung->>GiaoDien: Nhập tên nhân viên
        GiaoDien->>Camera: Yêu cầu kích hoạt
        Camera->>GiaoDien: Kích hoạt thành công
        GiaoDien->>NguoiDung: Hướng dẫn vị trí khuôn mặt
        
        loop Chụp 30 ảnh ở 5 vị trí khác nhau
            GiaoDien->>NguoiDung: Yêu cầu xoay đầu vào vị trí
            NguoiDung->>Camera: Thực hiện theo hướng dẫn
            Camera->>GiaoDien: Chụp ảnh
            GiaoDien->>YuNet: Gửi ảnh để phát hiện khuôn mặt
            YuNet->>GiaoDien: Vị trí khuôn mặt
            GiaoDien->>NguoiDung: Cập nhật tiến trình
        end
        
        GiaoDien->>YuNet: Phát hiện khuôn mặt trong các ảnh
        YuNet->>GiaoDien: Vị trí các khuôn mặt
        GiaoDien->>SFace: Gửi ảnh khuôn mặt được cắt
        SFace->>GiaoDien: Vector đặc trưng khuôn mặt
        GiaoDien->>CSDL: Lưu thông tin nhân viên + vector
        CSDL->>GiaoDien: Xác nhận lưu thành công
        GiaoDien->>NguoiDung: Thông báo đăng ký thành công
    
    else Chấm công
        NguoiDung->>GiaoDien: Chọn "Chấm Công"
        GiaoDien->>Camera: Yêu cầu kích hoạt
        Camera->>GiaoDien: Kích hoạt thành công
        
        loop Chụp ảnh để nhận diện
            Camera->>GiaoDien: Cung cấp khung hình
            GiaoDien->>YuNet: Gửi ảnh để phát hiện khuôn mặt
            YuNet->>GiaoDien: Vị trí khuôn mặt
            GiaoDien->>NguoiDung: Hiển thị khung khuôn mặt
        end
        
        NguoiDung->>GiaoDien: Nhấn nút "Chấm Công"
        
        loop Chụp 30 ảnh để xác thực
            Camera->>GiaoDien: Khung hình
            GiaoDien->>YuNet: Phát hiện khuôn mặt
            YuNet->>GiaoDien: Vị trí khuôn mặt
            GiaoDien->>NguoiDung: Cập nhật tiến trình
        end
        
        GiaoDien->>YuNet: Phát hiện khuôn mặt trong các ảnh
        YuNet->>GiaoDien: Vị trí các khuôn mặt
        GiaoDien->>SFace: Gửi ảnh khuôn mặt được cắt
        SFace->>GiaoDien: Vector đặc trưng khuôn mặt
        GiaoDien->>CSDL: Truy vấn tìm nhân viên phù hợp
        
        alt Tìm thấy nhân viên
            CSDL->>GiaoDien: Thông tin nhân viên
            GiaoDien->>CSDL: Ghi nhận chấm công
            CSDL->>GiaoDien: Xác nhận ghi nhận thành công
            GiaoDien->>CSV: Yêu cầu xuất báo cáo
            CSV->>GiaoDien: Báo cáo đã tạo
            GiaoDien->>NguoiDung: Hiển thị thông báo thành công
        else Không tìm thấy
            CSDL->>GiaoDien: Không tìm thấy kết quả phù hợp
            GiaoDien->>NguoiDung: Thông báo không nhận diện được
        end
    end
    
    %% Kết thúc phiên làm việc
    NguoiDung->>GiaoDien: Đóng ứng dụng
    GiaoDien->>Camera: Giải phóng tài nguyên
    GiaoDien->>NguoiDung: Xác nhận đã đóng
```
