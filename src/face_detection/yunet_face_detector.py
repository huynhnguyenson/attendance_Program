import cv2
import numpy as np
import os

class YuNetFaceDetector:
    """Lớp phát hiện và cắt khuôn mặt bằng YuNet."""
    
    def __init__(self, detector_path="src/models/face_detection_yunet_2023mar.onnx"):
        """Khởi tạo với mô hình YuNet."""
        self.detector = cv2.FaceDetectorYN_create(detector_path, "", (320, 320), 0.9, 0.3, 5000)
    
    def detect_and_crop(self, image, target_size=(112, 112), crop_dir="crop_employees", name=None, photo_idx=None):
        """
        Phát hiện và cắt khuôn mặt từ ảnh thô, lưu ảnh đã cắt vào thư mục crop_employees.

        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào (BGR hoặc grayscale).
        target_size : tuple
            Kích thước đầu ra (default: (112, 112)).
        crop_dir : str
            Thư mục lưu ảnh đã cắt (default: 'crop_employees').
        name : str, optional
            Tên nhân viên để đặt tên file.
        photo_idx : int, optional
            Số thứ tự ảnh để đặt tên file.

        Returns:
        --------
        face_img : numpy.ndarray
            Ảnh màu của khuôn mặt, hoặc None nếu không tìm thấy khuôn mặt.
        face_path : str or None
            Đường dẫn đến ảnh đã cắt, hoặc None nếu không lưu được.
        """
        print(f"detect_and_crop - Ảnh đầu vào shape: {image.shape}")
        
        # Chuyển grayscale sang BGR nếu cần
        if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            print("Đã chuyển đổi ảnh grayscale sang BGR")
        
        # Thiết lập kích thước đầu vào
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        
        # Phát hiện khuôn mặt
        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            print("Không tìm thấy khuôn mặt")
            return None, None
        
        # Lấy khuôn mặt đầu tiên
        face = faces[0]
        x, y, w, h = face[:4].astype(int)
        
        # Kiểm tra vùng cắt hợp lệ
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height:
            print("Vùng khuôn mặt không hợp lệ")
            return None, None
        
        # Cắt và chuẩn hóa
        face_img = image[y:y+h, x:x+w]
        if face_img.size == 0:
            print("Ảnh khuôn mặt rỗng sau khi cắt")
            return None, None
        face_img = cv2.normalize(face_img, None, 50, 200, cv2.NORM_MINMAX)
        face_img = cv2.resize(face_img, target_size, interpolation=cv2.INTER_AREA)
        
        # Kiểm tra ảnh đồng nhất
        gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        if np.all(gray_face == gray_face[0, 0]):
            print("Ảnh khuôn mặt đồng nhất")
            return None, None
        
        print(f"Khuôn mặt đã cắt và resize: {face_img.shape}")
        
        # Lưu ảnh đã cắt
        face_path = None
        if name and photo_idx is not None:
            if not os.path.exists(crop_dir):
                os.makedirs(crop_dir)
            face_path = os.path.join(crop_dir, f"{name.replace(' ', '_').lower()}_{photo_idx}.jpg")
            cv2.imwrite(face_path, face_img)
            print(f"Đã lưu ảnh khuôn mặt: {face_path}")
        
        return face_img, face_path