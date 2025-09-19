import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
import os
import time
import logging
import sys
from sklearn.decomposition import PCA
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # Thêm thư mục src vào path

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

from embedding.ml_custom_embedding import MLCustomEmbedding

class ReducedMLCustomEmbedding(MLCustomEmbedding):
    """
    Class trích xuất đặc trưng khuôn mặt với giảm chiều bằng PCA cho các mô hình ML (KNN, SVM).
    """
    
    def __init__(self, config=None):
        """
        Khởi tạo đối tượng với thêm config cho PCA.
        """
        if config is None:
            config = {}
        super().__init__(config)
        self.config['pca_components'] = config.get('pca_components', 128)  # Số chiều mong muốn, mặc định 128
        self.config['variance_ratio'] = config.get('variance_ratio', None)  # Tùy chọn giữ tỷ lệ variance
        logging.info(f"Đã khởi tạo ReducedMLCustomEmbedding với pca_components={self.config['pca_components']}, variance_ratio={self.config['variance_ratio']}")

    def extract_embeddings_for_attendance(self, input_data, is_directory=True):
        """
        Trích xuất đặc trưng từ ảnh trong thư mục hoặc danh sách ảnh, giảm chiều bằng PCA, rồi tính embedding trung bình.
        Args:
            input_data: Đường dẫn thư mục hoặc danh sách ảnh (numpy arrays).
            is_directory: True nếu input_data là đường dẫn thư mục, False nếu là danh sách ảnh.
        """
        start_time = time.time()
        try:
            embeddings = []
            processed_images = 0
            
            if is_directory:
                if not os.path.exists(input_data):
                    logging.error(f"Thư mục {input_data} không tồn tại")
                    return None
                
                for file_name in os.listdir(input_data):
                    if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        img_path = os.path.join(input_data, file_name)
                        image = cv2.imread(img_path)
                        if image is None:
                            logging.warning(f"Không thể đọc ảnh: {img_path}")
                            continue
                        if image.shape[:2] != (112, 112):
                            image = cv2.resize(image, (112, 112), interpolation=cv2.INTER_AREA)
                        embedding = self.extract_embedding(image)
                        if embedding is not None:
                            embeddings.append(embedding)
                            processed_images += 1
            else:
                for image in input_data:
                    if image is None or image.shape != (112, 112, 3):
                        logging.warning("Ảnh trong danh sách không hợp lệ")
                        continue
                    embedding = self.extract_embedding(image)
                    if embedding is not None:
                        embeddings.append(embedding)
                        processed_images += 1
            
            if not embeddings:
                logging.error("Không trích xuất được đặc trưng từ bất kỳ ảnh nào")
                return None
            
            embeddings = np.array(embeddings)  # Chuyển thành ma trận N x D
            n_samples, n_features = embeddings.shape
            logging.info(f"Ma trận embeddings: {n_samples} mẫu, {n_features} chiều gốc")
            
            # Áp dụng PCA để giảm chiều nếu có nhiều hơn 1 ảnh
            if len(embeddings) > 1:
                # Điều chỉnh n_components để không vượt quá n_samples - 1
                effective_components = self.config['pca_components']
                if self.config['variance_ratio'] is not None:
                    # Nếu có variance_ratio, ưu tiên giữ tỷ lệ variance
                    pca = PCA(n_components=self.config['variance_ratio'])
                else:
                    # Giới hạn n_components <= n_samples - 1
                    effective_components = min(effective_components, n_samples - 1)
                    if effective_components < 1:
                        effective_components = 1
                    pca = PCA(n_components=effective_components)
                
                reduced_embeddings = pca.fit_transform(embeddings)
                explained_var = np.sum(pca.explained_variance_ratio_)
                logging.info(f"Đã giảm chiều từ {n_features} xuống {reduced_embeddings.shape[1]} bằng PCA. Explained variance: {explained_var:.4f} (giữ {explained_var*100:.1f}% thông tin)")
            else:
                reduced_embeddings = embeddings  # Nếu chỉ 1 ảnh, không giảm chiều
                logging.warning("Chỉ có 1 ảnh, skip PCA.")
            
            # Tính embedding trung bình
            avg_embedding = np.mean(reduced_embeddings, axis=0)
            if np.any(np.isnan(avg_embedding)) or np.any(np.isinf(avg_embedding)):
                logging.error("Embedding trung bình chứa NaN hoặc Inf")
                return None
            
            # Chuẩn hóa embedding trung bình
            norm = np.linalg.norm(avg_embedding)
            if norm == 0:
                logging.error("Norm của embedding trung bình bằng 0")
                return None
            avg_embedding = avg_embedding / norm
            
            logging.info(f"Tính embedding trung bình Reduced ML sau {time.time() - start_time:.2f} giây: {processed_images} ảnh, shape={avg_embedding.shape}")
            return avg_embedding.astype(np.float32)
        except Exception as e:
            logging.error(f"Lỗi khi tính embedding trung bình với PCA: {e}")
            return None