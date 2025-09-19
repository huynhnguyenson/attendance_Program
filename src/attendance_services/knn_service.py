import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib
import os
import sys
import logging
# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Thêm thư mục src vào path (giả sử file ở src/services)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from services.database import get_db_connection


class KNNService:
    def __init__(self, model_path=None):
        """
        Khởi tạo dịch vụ KNN.

        Parameters:
        -----------
        model_path : str
            Đường dẫn tới file mô hình KNN đã huấn luyện.
        """
        self.knn_model = None
        self.employee_ids = []
        self.employee_names = {}
        self.embedding_column = None
        self.model_path = model_path
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)

    def load_model(self, model_path):
        """
        Tải mô hình KNN đã huấn luyện từ file.

        Parameters:
        -----------
        model_path : str
            Đường dẫn tới file mô hình.

        Returns:
        --------
        bool
            True nếu tải thành công, False nếu thất bại.
        """
        try:
            model_data = joblib.load(model_path)
            self.knn_model = model_data['knn_model']
            self.employee_ids = model_data['employee_ids']
            self.employee_names = model_data['employee_names']
            self.embedding_column = model_data['embedding_column']
            logging.info(f"Đã tải mô hình KNN từ {model_path}")
            logging.info(f"Chi tiết mô hình: n_neighbors={self.knn_model.n_neighbors}, "
                        f"n_samples={len(self.employee_ids)}, embedding_column={self.embedding_column}")
            return True
        except Exception as e:
            logging.error(f"Lỗi khi tải mô hình KNN từ {model_path}: {e}")
            return False

    def train_model(self, n_neighbors=1, output_dir='src/models'):
        """
        Huấn luyện mô hình KNN cho các cột sface_encoding, ml_encoding, pca_encoding.

        Parameters:
        -----------
        n_neighbors : int
            Số lượng láng giềng cho KNN.
        output_dir : str
            Thư mục lưu các mô hình đã huấn luyện.

        Returns:
        --------
        bool
            True nếu ít nhất một mô hình được huấn luyện thành công, False nếu tất cả thất bại.
        """
        embedding_columns = ['sface_encoding', 'ml_encoding', 'pca_encoding']
        success_count = 0

        try:
            with get_db_connection() as conn:
                with conn.cursor() as cursor:
                    for column in embedding_columns:
                        output_file = os.path.join(output_dir, f"knn_{column.replace('_encoding', '')}_model.pkl")
                        logging.info(f"Training KNN for {column}, n_neighbors={n_neighbors}, output={output_file}")

                        # Check if column exists
                        cursor.execute("""
                            SELECT column_name 
                            FROM information_schema.columns 
                            WHERE table_name = 'employees' AND column_name = %s
                        """, (column,))
                        if not cursor.fetchone():
                            logging.warning(f"Column {column} does not exist in employees table. Skipping.")
                            continue

                        # Query employees with valid embeddings
                        query = f"SELECT id, name, {column} FROM employees WHERE {column} IS NOT NULL"
                        cursor.execute(query)
                        results = cursor.fetchall()

                        if not results:
                            logging.warning(f"No employees found with valid {column}. Skipping.")
                            continue

                        # Extract IDs, names, and embeddings
                        employee_ids = []
                        employee_names = []
                        embeddings = []
                        for row in results:
                            employee_id, name, encoding_bytes = row
                            try:
                                embedding = np.frombuffer(encoding_bytes, dtype=np.float32)
                                if embedding.size == 0 or np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                                    logging.warning(f"Invalid {column} for employee ID={employee_id}, name={name}")
                                    continue
                                employee_ids.append(employee_id)
                                employee_names.append(name)
                                embeddings.append(embedding)
                            except Exception as e:
                                logging.warning(f"Error processing {column} for employee ID={employee_id}: {e}")
                                continue

                        if not embeddings:
                            logging.warning(f"No valid embeddings extracted from {column}. Skipping.")
                            continue

                        logging.info(f"Loaded {len(embeddings)} valid embeddings from {column}")
                        logging.info(f"Embedding dimension: {embeddings[0].shape}")

                        # Train KNN model
                        n_neighbors = min(n_neighbors, len(employee_ids))  # Đảm bảo n_neighbors <= số mẫu
                        knn = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean')
                        knn.fit(embeddings, employee_ids)

                        # Save model and metadata
                        model_data = {
                            'knn_model': knn,
                            'employee_ids': employee_ids,
                            'employee_names': {str(eid): name for eid, name in zip(employee_ids, employee_names)},
                            'embedding_column': column
                        }

                        os.makedirs(os.path.dirname(output_file), exist_ok=True)
                        joblib.dump(model_data, output_file)
                        logging.info(f"Saved KNN model to {output_file}")
                        logging.info(f"KNN model details: n_neighbors={n_neighbors}, n_samples={len(employee_ids)}")
                        success_count += 1

            return success_count > 0

        except Exception as e:
            logging.error(f"Error during KNN training: {e}")
            return False

    def predict(self, embeddings, threshold=0.3):
        """
        Dự đoán nhân viên từ embeddings.

        Parameters:
        -----------
        embeddings : list or np.ndarray
            Danh sách embeddings hoặc một embedding duy nhất.
        threshold : float
            Ngưỡng độ tin cậy (default: 0.3).

        Returns:
        --------
        employee_id : int or None
            ID nhân viên được nhận diện.
        employee_name : str or None
            Tên nhân viên được nhận diện.
        confidence : float
            Độ tin cậy của dự đoán.
        """
        if not self.knn_model or not self.employee_ids:
            logging.error("Mô hình KNN chưa được khởi tạo hoặc không có dữ liệu nhân viên!")
            return None, None, 0.0

        try:
            if isinstance(embeddings, list):
                if not embeddings:
                    logging.error("Danh sách embeddings rỗng!")
                    return None, None, 0.0
                avg_embedding = np.mean(embeddings, axis=0).reshape(1, -1)
            else:
                avg_embedding = embeddings.reshape(1, -1)

            distances, indices = self.knn_model.kneighbors(avg_embedding, n_neighbors=1)
            distance = distances[0][0]
            confidence = 1.0 / (1.0 + distance)  # Điều chỉnh công thức confidence
            if confidence < threshold:
                logging.info(f"Không tìm thấy khớp (distance={distance:.4f}, confidence={confidence:.4f})")
                return None, None, confidence

            employee_id = self.employee_ids[indices[0][0]]
            employee_name = self.employee_names.get(str(employee_id), "Unknown")
            logging.info(f"Dự đoán: ID={employee_id}, Name={employee_name}, "
                        f"Distance={distance:.4f}, Confidence={confidence:.4f}")
            return employee_id, employee_name, confidence
        except Exception as e:
            logging.error(f"Lỗi khi dự đoán KNN: {e}")
            return None, None, 0.0