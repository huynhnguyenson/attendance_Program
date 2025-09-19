import cv2
import numpy as np
from yunet_face_detector import YuNetFaceDetector
from ml_custom_embedding import MLCustomEmbedding
from knn_service import KNNService
from svm_service import SVMService
from services.database import get_db_connection

class EnsembleService:
    """Dịch vụ nhận diện khuôn mặt bằng tổ hợp KNN và SVM."""
    
    def __init__(self, detector_path='src/models/face_detection_yunet_2023mar.onnx'):
        """Khởi tạo dịch vụ."""
        self.face_detector = YuNetFaceDetector(detector_path=detector_path)
        self.ml_embedder = MLCustomEmbedding()
        self.knn_service = KNNService()
        self.svm_service = SVMService()
        self.employee_ids = []
        self.employee_names = []
        self.load_employees()
    
    def load_employees(self):
        """Tải dữ liệu nhân viên từ cơ sở dữ liệu."""
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT id, name FROM employees WHERE face_encoding IS NOT NULL")
                    employees = cursor.fetchall()
            
            self.employee_ids = [emp[0] for emp in employees]
            self.employee_names = [emp[1] for emp in employees]
            print(f"Đã tải {len(self.employee_ids)} nhân viên")
        except Exception as e:
            print(f"Lỗi khi tải nhân viên: {e}")
            self.employee_ids = []
            self.employee_names = []
    
    def predict(self, image, threshold=0.05):
        """
        Dự đoán nhãn và độ tin cậy bằng tổ hợp KNN và SVM.

        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào.
        threshold : float
            Ngưỡng độ tin cậy.

        Returns:
        --------
        label : int or None
            Nhãn dự đoán.
        confidence : float
            Độ tin cậy.
        """
        try:
            gray_face, color_face = self.face_detector.detect_and_crop(image, target_size=(128, 128))
            if gray_face is None:
                return None, 0.0
            
            features = self.ml_embedder.extract_embedding((gray_face, color_face))
            if features is None:
                return None, 0.0
            
            knn_id, knn_conf = self.knn_service.predict(features, threshold=threshold)
            svm_id, svm_conf = self.svm_service.predict(features, threshold=threshold)
            
            if knn_id is None and svm_id is None:
                return None, max(knn_conf, svm_conf)
            
            if knn_id == svm_id and knn_id is not None:
                confidence = 0.6 * knn_conf + 0.4 * svm_conf
                return knn_id, min(1.0, confidence * 1.2)
            
            if knn_id is not None and svm_id is None:
                return knn_id, knn_conf * 0.8
            if svm_id is not None and knn_id is None:
                return svm_id, svm_conf * 0.8
            
            confidence = max(knn_conf, svm_conf)
            return knn_id if knn_conf > svm_conf else svm_id, confidence
        except Exception as e:
            print(f"Lỗi khi dự đoán: {e}")
            return None, 0.0
    
    def process_photos_ensemble(self, photo_paths, threshold=0.05):
        """
        Xử lý nhận diện sử dụng thuật toán Ensemble.

        Parameters:
        -----------
        photo_paths : list
            Danh sách đường dẫn ảnh cần xử lý.
        threshold : float
            Ngưỡng tin cậy để chấp nhận kết quả nhận diện.

        Returns:
        --------
        employee_id : int or None
            ID nhân viên được nhận diện.
        employee_name : str or None
            Tên nhân viên được nhận diện.
        """
        matches = {}
        confidence_scores = {}
        id_to_name = {id: name for id, name in zip(self.employee_ids, self.employee_names)}
        
        for photo_path in photo_paths:
            try:
                image = cv2.imread(photo_path)
                if image is None:
                    print(f"Không thể đọc ảnh {photo_path}")
                    continue
                
                employee_id, confidence = self.predict(image, threshold=threshold)
                if employee_id is not None:
                    if employee_id not in matches:
                        matches[employee_id] = 0
                        confidence_scores[employee_id] = []
                    matches[employee_id] += 1 + confidence
                    confidence_scores[employee_id].append(confidence)
                    print(f"Ảnh {photo_path} khớp với {id_to_name.get(employee_id, 'Unknown')} (độ tin cậy: {confidence:.2f})")
                else:
                    print(f"Ảnh {photo_path} không khớp với ai (độ tin cậy dưới ngưỡng {threshold})")
                
            except Exception as e:
                print(f"Lỗi khi xử lý {photo_path}: {e}")
        
        if not matches:
            print("Không nhận diện được nhân viên nào!")
            return None, None
        
        best_employee_id = max(matches, key=matches.get)
        best_count = matches[best_employee_id]
        avg_confidence = sum(confidence_scores[best_employee_id]) / len(confidence_scores[best_employee_id])
        
        if best_count < 1:
            print(f"Không đủ ảnh khớp cho nhân viên {id_to_name.get(best_employee_id, 'Unknown')} ({best_count}/{len(photo_paths)})")
            return None, None
        
        best_employee_name = id_to_name.get(best_employee_id, "Unknown")
        print(f"Nhận diện nhân viên: {best_employee_name} với {best_count} ảnh khớp (độ tin cậy trung bình: {avg_confidence:.2f})")
        
        if hasattr(best_employee_id, 'item'):
            best_employee_id = int(best_employee_id)
        
        return best_employee_id, best_employee_name