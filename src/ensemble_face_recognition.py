import cv2
import numpy as np
import os
from ml_face_recognition import MLFaceRecognition

class EnsembleFaceRecognition:
    """
    Kết hợp nhiều mô hình ML để tăng độ chính xác nhận diện khuôn mặt
    """
    def __init__(self, detector_path=None):
        """
        Khởi tạo mô hình Ensemble Face Recognition
        
        Parameters:
        -----------
        detector_path : str, default=None
            Đường dẫn tới mô hình YuNet dùng để phát hiện khuôn mặt
        """
        # Khởi tạo các mô hình thành phần
        self.knn_model = MLFaceRecognition('knn', detector_path=detector_path)
        self.svm_model = MLFaceRecognition('svm', detector_path=detector_path)
        
        # Lưu lại detector path để dùng lại nếu cần
        if detector_path is None:
            detector_path = "models/face_detection_yunet_2023mar.onnx"
        self.detector_path = detector_path
        
        # Sử dụng detector từ một trong các mô hình
        self.detector = self.knn_model.detector
    
    def preprocess_face(self, image):
        """
        Tiền xử lý khuôn mặt từ ảnh đầu vào
        
        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào BGR
            
        Returns:
        --------
        face_img : numpy.ndarray
            Ảnh khuôn mặt đã xử lý, None nếu không tìm thấy khuôn mặt
        """
        # Kiểm tra nếu ảnh đầu vào là grayscale, chuyển đổi thành BGR trước khi xử lý
        if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
            # Đây là ảnh grayscale, chuyển đổi thành BGR
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
        # Sử dụng phương thức của mô hình KNN
        return self.knn_model.preprocess_face(image)
    
    def predict(self, image, threshold=0.1):
        """
        Dự đoán nhãn cho một ảnh đầu vào
        
        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào BGR
        threshold : float, default=0.1
            Ngưỡng tin cậy để chấp nhận dự đoán
            
        Returns:
        --------
        label : int or None
            Nhãn dự đoán (id nhân viên), None nếu độ tin cậy thấp
        confidence : float
            Độ tin cậy của dự đoán (0-1)
        """
        # Tiền xử lý ảnh
        face_img = self.preprocess_face(image)
        if face_img is None:
            return None, 0.0
        
        try:
            # Dự đoán từ các mô hình với ngưỡng thấp hơn để tăng tính toàn diện
            knn_label, knn_confidence = self.knn_model.predict(face_img, threshold=threshold-0.05)
            svm_label, svm_confidence = self.svm_model.predict(face_img, threshold=threshold-0.05)
            
            # Tăng độ tin cậy tối thiểu
            if knn_confidence > 0:
                knn_confidence = max(0.3, knn_confidence)
            if svm_confidence > 0:
                svm_confidence = max(0.3, svm_confidence)
            
            # Chiến lược ensemble - Weighted Voting
            # Nếu cả hai mô hình đều không nhận diện được
            if knn_label is None and svm_label is None:
                return None, 0.0
            
            # Nếu chỉ một mô hình nhận diện được
            if knn_label is None:
                # Chuyển đổi sang Python int nếu là numpy type
                if hasattr(svm_label, 'item'):
                    svm_label = int(svm_label)
                return svm_label, svm_confidence
            if svm_label is None:
                # Chuyển đổi sang Python int nếu là numpy type
                if hasattr(knn_label, 'item'):
                    knn_label = int(knn_label)
                return knn_label, knn_confidence
            
            # Nếu cả hai mô hình cùng nhận diện một người
            if knn_label == svm_label:
                # Lấy độ tin cậy trung bình có trọng số
                # SVM thường có độ tin cậy cao hơn KNN, nên cấp trọng số cao hơn cho SVM
                weighted_confidence = 0.4 * knn_confidence + 0.6 * svm_confidence
                
                # Tăng độ tin cậy khi cả hai mô hình đồng ý
                weighted_confidence = min(1.0, weighted_confidence * 1.2)  # Tăng thêm 20%
                
                # Chuyển đổi sang Python int nếu là numpy type
                if hasattr(knn_label, 'item'):
                    knn_label = int(knn_label)
                    
                return knn_label, weighted_confidence
            
            # Nếu hai mô hình nhận diện khác nhau, chọn mô hình có độ tin cậy cao hơn
            if knn_confidence > svm_confidence * 1.1:  # KNN phải cao hơn SVM ít nhất 10%
                # Chuyển đổi sang Python int nếu là numpy type
                if hasattr(knn_label, 'item'):
                    knn_label = int(knn_label)
                return knn_label, knn_confidence
            else:
                # Chuyển đổi sang Python int nếu là numpy type
                if hasattr(svm_label, 'item'):
                    svm_label = int(svm_label)
                return svm_label, svm_confidence
        except Exception as e:
            print(f"Lỗi khi dự đoán với Ensemble: {e}")
            return None, 0.0
    
    def train(self, face_images, labels):
        """
        Huấn luyện tất cả các mô hình thành phần
        
        Parameters:
        -----------
        face_images : list of numpy.ndarray
            Danh sách các ảnh khuôn mặt đã xử lý
        labels : list
            Danh sách nhãn (id nhân viên) tương ứng
            
        Returns:
        --------
        success : bool
            True nếu huấn luyện thành công
        """
        knn_success = self.knn_model.train(face_images, labels)
        svm_success = self.svm_model.train(face_images, labels)
        
        return knn_success and svm_success

# Hàm tiện ích để huấn luyện mô hình Ensemble từ dữ liệu nhân viên
def train_ensemble_from_database(connection_string, detector_path=None):
    """
    Huấn luyện mô hình Ensemble từ dữ liệu nhân viên trong database
    
    Parameters:
    -----------
    connection_string : str
        Connection string tới PostgreSQL database
    detector_path : str, default=None
        Đường dẫn tới mô hình YuNet
        
    Returns:
    --------
    success : bool
        True nếu huấn luyện thành công
    """
    import psycopg2
    import io
    from PIL import Image
    
    try:
        # Khởi tạo mô hình Ensemble
        ensemble_model = EnsembleFaceRecognition(detector_path=detector_path)
        
        # Kết nối database
        conn = psycopg2.connect(connection_string)
        cursor = conn.cursor()
        
        # Truy vấn lấy ảnh và id nhân viên
        cursor.execute("SELECT id, photo FROM employees")
        rows = cursor.fetchall()
        
        if not rows:
            print("Không có dữ liệu nhân viên trong database")
            return False
        
        face_images = []
        labels = []
        
        # Xử lý từng nhân viên
        for employee_id, photo_blob in rows:
            # Chuyển đổi blob thành ảnh
            photo_bytes = bytes(photo_blob)
            image = Image.open(io.BytesIO(photo_bytes))
            image = np.array(image)
            
            # Tiền xử lý khuôn mặt
            face_img = ensemble_model.preprocess_face(image)
            
            if face_img is not None:
                face_images.append(face_img)
                labels.append(employee_id)
                print(f"Đã xử lý nhân viên ID {employee_id}")
            else:
                print(f"Không tìm thấy khuôn mặt trong ảnh của nhân viên ID {employee_id}")
        
        # Đóng kết nối
        cursor.close()
        conn.close()
        
        # Huấn luyện mô hình
        if face_images:
            return ensemble_model.train(face_images, labels)
        else:
            print("Không có dữ liệu khuôn mặt để huấn luyện")
            return False
            
    except Exception as e:
        print(f"Lỗi khi huấn luyện từ database: {e}")
        return False