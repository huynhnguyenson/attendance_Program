import numpy as np
import psycopg2
import logging
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from services.database import get_db_connection

class SFaceService:
    """Dịch vụ nhận diện khuôn mặt bằng SFace, kéo dữ liệu từ DB và so sánh embedding."""

    def __init__(self):
        """Khởi tạo dịch vụ."""
        logging.info("Khởi tạo SFaceService...")
        self.employee_ids = []
        self.employee_names = []
        self.employee_encodings = []
        self.load_employees()

    def load_employees(self):
        """Tải dữ liệu nhân viên từ cơ sở dữ liệu."""
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute("SELECT id, name, sface_encoding FROM employees WHERE sface_encoding IS NOT NULL")
                    employees = cursor.fetchall()

            self.employee_ids = [emp[0] for emp in employees]
            self.employee_names = [emp[1] for emp in employees]
            self.employee_encodings = [np.frombuffer(emp[2], dtype=np.float32) for emp in employees]
            logging.info(f"Đã tải {len(self.employee_ids)} nhân viên")
            if not employees:
                logging.warning("Không tìm thấy nhân viên nào với sface_encoding hợp lệ")
        except Exception as e:
            logging.error(f"Lỗi khi tải nhân viên: {e}")
            self.employee_ids = []
            self.employee_names = []
            self.employee_encodings = []

    def get_employee_name(self, employee_id):
        """Lấy tên nhân viên từ employee_id."""
        try:
            index = self.employee_ids.index(employee_id)
            return self.employee_names[index]
        except (ValueError, IndexError):
            return f"Nhân viên ID {employee_id}"

    def predict(self, embedding, threshold=0.6, distance_metric='euclidean'):
        """
        Dự đoán nhân viên từ embedding với thuật toán khoảng cách được chọn.

        Parameters:
        -----------
        embedding : np.ndarray
            Embedding của khuôn mặt cần nhận diện.
        threshold : float
            Ngưỡng khoảng cách (default: 0.6).
        distance_metric : str
            Loại khoảng cách: 'euclidean', 'manhattan', hoặc 'cosine'.

        Returns:
        --------
        employee_id : int or None
            ID nhân viên được nhận diện.
        employee_name : str or None
            Tên nhân viên được nhận diện.
        confidence : float
            Độ tin cậy của dự đoán.
        """
        logging.info(f"Bắt đầu dự đoán với SFace (khoảng cách: {distance_metric})...")
        if embedding is None or not self.employee_encodings:
            logging.error("Embedding None hoặc không có dữ liệu nhân viên")
            return None, None, 0.0

        try:
            # Chuẩn hóa embedding đầu vào
            norm = np.linalg.norm(embedding)
            if norm == 0:
                logging.error("Norm của embedding đầu vào bằng 0")
                return None, None, 0.0
            embedding = embedding / norm

            distances = []
            for enc in self.employee_encodings:
                if distance_metric == 'euclidean':
                    dist = np.linalg.norm(embedding - enc)
                elif distance_metric == 'manhattan':
                    dist = np.sum(np.abs(embedding - enc))
                elif distance_metric == 'cosine':
                    enc_norm = np.linalg.norm(enc)
                    if enc_norm == 0:
                        logging.warning("Norm của encoding trong DB bằng 0, bỏ qua")
                        continue
                    dist = 1.0 - np.dot(embedding, enc) / (norm * enc_norm)
                else:
                    logging.error(f"Khoảng cách không hỗ trợ: {distance_metric}")
                    raise ValueError(f"Khoảng cách không hỗ trợ: {distance_metric}")
                distances.append(dist)

            if not distances:
                logging.error("Không có encoding hợp lệ để so sánh")
                return None, None, 0.0

            best_match_index = np.argmin(distances)
            min_distance = distances[best_match_index]

            # Điều chỉnh ngưỡng và độ tin cậy theo metric
            if distance_metric == 'cosine':
                confidence = 1.0 - min_distance  # Cosine: 0 (giống nhau) -> 1 (khác nhau)
                adjusted_threshold = 0.4  # Ngưỡng thấp hơn cho cosine
            else:
                confidence = max(0.3, 1.0 - (min_distance / (2.0 if distance_metric == 'euclidean' else 4.0)))
                adjusted_threshold = threshold

            logging.info(f"Khoảng cách nhỏ nhất ({distance_metric}): {min_distance:.4f}, Độ tin cậy: {confidence:.4f}")
            if confidence >= adjusted_threshold:
                employee_id = self.employee_ids[best_match_index]
                if hasattr(employee_id, 'item'):
                    employee_id = int(employee_id.item())
                employee_name = self.get_employee_name(employee_id)
                logging.info(f"Nhận diện: {employee_name} (ID: {employee_id})")
                return employee_id, employee_name, confidence
            logging.info("Không tìm thấy khớp với ngưỡng")
            return None, None, confidence
        except Exception as e:
            logging.error(f"Lỗi khi dự đoán: {e}")
            return None, None, 0.0