import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import joblib
import os
import logging
import sys
import time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from services.database import get_db_connection

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SVMService:
    """
    Dịch vụ nhận diện khuôn mặt bằng SVM.
    """

    def __init__(self, model_dir='src/models'):
        """
        Khởi tạo dịch vụ SVM.

        Parameters:
        -----------
        model_dir : str
            Thư mục chứa các mô hình đã huấn luyện (default: 'src/models').
        """
        self.model_dir = model_dir
        self.model = None
        self.id_to_name = {}
        self.employee_ids = []
        self.embedding_column = None
        self.feature_count = None
        self.model_path = None
        logging.info(f"Khởi tạo SVMService với model_dir={model_dir}")

    def load_model(self, model_path):
        """
        Tải mô hình SVM từ file.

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
            if os.path.exists(model_path):
                model_data = joblib.load(model_path)
                self.model = model_data.get('svm_model')
                self.employee_ids = model_data.get('employee_ids', [])
                self.id_to_name = model_data.get('employee_names', {})
                self.embedding_column = model_data.get('embedding_column')
                self.feature_count = model_data.get('feature_count')
                self.model_path = model_path
                logging.info(f"Đã tải mô hình SVM từ {model_path}")
                logging.info(f"Chi tiết mô hình: kernel={self.model.kernel}, C={self.model.C}, "
                            f"n_samples={len(self.employee_ids)}, embedding_column={self.embedding_column}")
                return True
            else:
                logging.error(f"Không tìm thấy mô hình tại {model_path}")
                return False
        except Exception as e:
            logging.error(f"Lỗi khi tải mô hình SVM từ {model_path}: {e}")
            return False

    def train_model(self, kernel='rbf', C=1.0, output_dir='src/models'):
        """
        Huấn luyện mô hình SVM cho các cột sface_encoding, ml_encoding, pca_encoding.

        Parameters:
        -----------
        kernel : str
            Loại kernel cho SVM (default: 'rbf').
        C : float
            Tham số điều chỉnh SVM (default: 1.0).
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
                        output_file = os.path.join(output_dir, f"svm_{column.replace('_encoding', '')}_model.pkl")
                        logging.info(f"Training SVM for {column}, kernel={kernel}, C={C}, output={output_file}")
                        start_time = time.time()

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

                        # Check number of classes
                        unique_labels = len(set(employee_ids))
                        if unique_labels < 2:
                            logging.warning(f"Need at least 2 classes for SVM training, got {unique_labels} class. Skipping.")
                            continue

                        # Check feature vector consistency
                        feature_lengths = [len(f) for f in embeddings]
                        if len(set(feature_lengths)) > 1:
                            logging.warning(f"Inconsistent feature vector lengths: {feature_lengths}")
                            continue

                        embeddings = np.array(embeddings)
                        employee_ids = np.array(employee_ids)

                        # Perform cross-validation if enough samples per class
                        if len(embeddings) == unique_labels:
                            logging.info("Each class has only 1 sample, skipping cross-validation")
                        else:
                            max_splits = min(5, min(np.bincount(employee_ids)))
                            if max_splits >= 2:
                                svm_model_temp = SVC(kernel=kernel, C=C, probability=True)
                                cv_scores = cross_val_score(svm_model_temp, embeddings, employee_ids, cv=max_splits, scoring='accuracy')
                                logging.info(f"Cross-validation ({max_splits}-fold) accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                            else:
                                logging.info("Too few samples per class, skipping cross-validation")

                        # Train SVM model
                        svm_model = SVC(kernel=kernel, C=C, probability=True)
                        svm_model.fit(embeddings, employee_ids)
                        logging.info("Trained SVM model successfully")

                        # Save model and metadata
                        model_data = {
                            'svm_model': svm_model,
                            'employee_ids': employee_ids,
                            'employee_names': {str(eid): name for eid, name in zip(employee_ids, employee_names)},
                            'embedding_column': column,
                            'feature_count': embeddings.shape[1]
                        }

                        os.makedirs(os.path.dirname(output_file), exist_ok=True)
                        joblib.dump(model_data, output_file)
                        logging.info(f"Saved SVM model to {output_file}")
                        logging.info(f"SVM model details: kernel={kernel}, C={C}, n_samples={len(employee_ids)}")
                        logging.info(f"Training time: {time.time() - start_time:.2f} seconds")
                        success_count += 1

            return success_count > 0

        except Exception as e:
            logging.error(f"Error during SVM training: {e}")
            return False

    def predict(self, embeddings, threshold=0.5):
        """
        Dự đoán nhân viên từ embeddings.

        Parameters:
        -----------
        embeddings : list or np.ndarray
            Danh sách embeddings hoặc một embedding duy nhất.
        threshold : float
            Ngưỡng độ tin cậy (default: 0.5).

        Returns:
        --------
        employee_id : int or None
            ID nhân viên được nhận diện.
        employee_name : str or None
            Tên nhân viên được nhận diện.
        confidence : float
            Độ tin cậy của dự đoán.
        """
        if self.model is None:
            logging.error("Mô hình SVM chưa được tải!")
            return None, None, 0.0

        try:
            if isinstance(embeddings, list):
                if not embeddings:
                    logging.error("Danh sách embeddings rỗng!")
                    return None, None, 0.0
                avg_embedding = np.mean(embeddings, axis=0)
            else:
                avg_embedding = embeddings

            avg_embedding = avg_embedding.reshape(1, -1)
            if self.feature_count and avg_embedding.shape[1] != self.feature_count:
                logging.error(f"Kích thước embedding {avg_embedding.shape[1]} không khớp với số đặc trưng của mô hình {self.feature_count}")
                return None, None, 0.0

            decision = self.model.decision_function(avg_embedding)
            confidence = np.max(decision)  # Độ tin cậy từ decision function
            if confidence >= threshold:
                predicted_id = self.model.predict(avg_embedding)[0]
                predicted_name = self.id_to_name.get(str(predicted_id), f"Unknown ID {predicted_id}")
                logging.info(f"Dự đoán SVM: {predicted_name} (ID: {predicted_id}, confidence: {confidence:.2f})")
                return predicted_id, predicted_name, confidence
            else:
                logging.info(f"Độ tin cậy thấp: {confidence:.2f} < {threshold}")
                return None, None, confidence
        except Exception as e:
            logging.error(f"Lỗi khi dự đoán SVM: {e}")
            return None, None, 0.0