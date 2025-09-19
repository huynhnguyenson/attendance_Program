import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops
import os
import time
import logging

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MLCustomEmbedding:
    """
    Class trích xuất đặc trưng khuôn mặt cho các mô hình ML (KNN, SVM).
    """
    
    def __init__(self, config=None):
        """
        Khởi tạo đối tượng trích xuất đặc trưng.
        """
        start_time = time.time()
        self.config = config if config else {
            'target_size': (112, 112),
            'lbp_radii': [1, 2, 3],
            'hog_orientations': 9,
            'hog_pixels_per_cell': (8, 8),
            'hog_cells_per_block': (2, 2),
            'haralick_distances': [1, 2, 3],
            'haralick_angles': [0, np.pi/4, np.pi/2, 3*np.pi/4],
            'weights': {'lbp': 2.0, 'hog': 1.5, 'haralick': 0.8, 'color': 1.2, 'pixel': 0.5}
        }
        logging.info(f"Đã khởi tạo MLCustomEmbedding sau {time.time() - start_time:.2f} giây")
    
    def preprocess_face(self, image):
        """
        Tiền xử lý ảnh khuôn mặt.
        """
        start_time = time.time()
        try:
            target_size = self.config['target_size']
            if image is None or image.size == 0 or len(image.shape) < 2:
                logging.error("Ảnh đầu vào không hợp lệ")
                return None, None
            
            if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            if image.shape[2] != 3:
                logging.error("Ảnh không có 3 kênh màu (BGR)")
                return None, None
            
            face_img_normalized = cv2.normalize(image, None, 50, 200, cv2.NORM_MINMAX)
            lab = cv2.cvtColor(face_img_normalized, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            filtered_img = cv2.bilateralFilter(enhanced_img, 9, 75, 75)
            gray_face = cv2.cvtColor(filtered_img, cv2.COLOR_BGR2GRAY)
            gray_face = cv2.resize(gray_face, target_size, interpolation=cv2.INTER_AREA)
            filtered_img = cv2.resize(filtered_img, target_size, interpolation=cv2.INTER_AREA)
            
            if np.all(gray_face == gray_face[0, 0]):
                logging.error("Ảnh grayscale đồng nhất")
                return None, None
                
            if np.any(np.isnan(gray_face)) or np.any(np.isnan(filtered_img)):
                logging.error("Ảnh sau tiền xử lý chứa NaN")
                return None, None
                
            logging.info(f"Đã tiền xử lý ảnh sau {time.time() - start_time:.2f} giây: grayscale_shape={gray_face.shape}, color_shape={filtered_img.shape}")
            return gray_face, filtered_img
        except Exception as e:
            logging.error(f"Lỗi khi tiền xử lý ảnh: {e}")
            return None, None
    
    def extract_embedding(self, image):
        """
        Trích xuất đặc trưng từ một ảnh khuôn mặt.
        """
        start_time = time.time()
        try:
            gray_face, color_face = self.preprocess_face(image)
            if gray_face is None or color_face is None:
                logging.error("Không thể tiền xử lý ảnh")
                return None
            
            # 1. LBP
            lbp_features = []
            for radius in self.config['lbp_radii']:
                n_points = 8 * radius
                lbp = local_binary_pattern(gray_face, n_points, radius, method="uniform")
                lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3),
                                        range=(0, n_points + 2))
                lbp_hist = lbp_hist.astype("float")
                lbp_sum = lbp_hist.sum()
                if lbp_sum == 0:
                    logging.error("LBP histogram rỗng")
                    return None
                lbp_hist /= (lbp_sum + 1e-7)
                lbp_features.append(lbp_hist)
            lbp_features = np.concatenate(lbp_features)
            if np.any(np.isnan(lbp_features)) or np.any(np.isinf(lbp_features)):
                logging.error("LBP features chứa NaN hoặc Inf")
                return None
            
            # 2. HOG
            hog_features_gray = hog(
                gray_face,
                orientations=self.config['hog_orientations'],
                pixels_per_cell=self.config['hog_pixels_per_cell'],
                cells_per_block=self.config['hog_cells_per_block'],
                block_norm='L2-Hys'
            )
            if np.any(np.isnan(hog_features_gray)) or np.any(np.isinf(hog_features_gray)):
                logging.error("HOG features (grayscale) chứa NaN hoặc Inf")
                return None
            b, g, r = cv2.split(color_face)
            hog_features_color = []
            for channel in [b, g, r]:
                hog_channel = hog(
                    channel,
                    orientations=self.config['hog_orientations'],
                    pixels_per_cell=self.config['hog_pixels_per_cell'],
                    cells_per_block=self.config['hog_cells_per_block'],
                    block_norm='L2-Hys'
                )
                if np.any(np.isnan(hog_channel)) or np.any(np.isinf(hog_channel)):
                    logging.error("HOG features (color) chứa NaN hoặc Inf")
                    return None
                hog_features_color.append(hog_channel)
            hog_features = np.concatenate([hog_features_gray] + hog_features_color)
            
            # 3. Haralick
            haralick_features = []
            gray_face_32 = (gray_face / 8).astype(np.uint8)
            if np.all(gray_face_32 == gray_face_32[0, 0]):
                logging.error("Ảnh grayscale đồng nhất, không tính được Haralick")
                return None
            glcm = graycomatrix(gray_face_32,
                              distances=self.config['haralick_distances'],
                              angles=self.config['haralick_angles'],
                              symmetric=True, normed=True)
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                prop_values = graycoprops(glcm, prop).flatten()
                if np.any(np.isnan(prop_values)) or np.any(np.isinf(prop_values)):
                    logging.error(f"Haralick feature ({prop}) chứa NaN hoặc Inf")
                    return None
                haralick_features.append(prop_values)
            haralick_features = np.concatenate(haralick_features)
            
            # 4. Color
            hsv_face = cv2.cvtColor(color_face, cv2.COLOR_BGR2HSV)
            color_features = []
            for channel in cv2.split(hsv_face):
                hist = cv2.calcHist([channel], [0], None, [32], [0, 256])
                hist_sum = np.sum(hist)
                if hist_sum == 0:
                    logging.error("Color histogram rỗng")
                    return None
                hist = hist.flatten() / (hist_sum + 1e-7)
                if np.any(np.isnan(hist)) or np.any(np.isinf(hist)):
                    logging.error("Color histogram chứa NaN hoặc Inf")
                    return None
                color_features.append(hist)
            color_features = np.concatenate(color_features)
            
            # 5. Pixel
            gray_downsampled = cv2.resize(gray_face, (32, 32), interpolation=cv2.INTER_AREA)
            pixel_features = gray_downsampled.flatten() / 255.0
            if np.any(np.isnan(pixel_features)) or np.any(np.isinf(pixel_features)):
                logging.error("Pixel features chứa NaN hoặc Inf")
                return None
            
            # Kết hợp đặc trưng
            weights = self.config['weights']
            all_features = [
                lbp_features * weights['lbp'],
                hog_features * weights['hog'],
                haralick_features * weights['haralick'],
                color_features * weights['color'],
                pixel_features * weights['pixel']
            ]
            combined_features = np.concatenate(all_features)
            norm = np.linalg.norm(combined_features)
            if norm == 0:
                logging.error("Lỗi: Norm của vector đặc trưng bằng 0")
                return None
            combined_features = combined_features / norm
            if np.any(np.isnan(combined_features)) or np.any(np.isinf(combined_features)):
                logging.error("Vector đặc trưng chứa NaN hoặc Inf sau khi chuẩn hóa")
                return None
            
            logging.info(f"Trích xuất đặc trưng ML sau {time.time() - start_time:.2f} giây: shape={combined_features.shape}")
            return combined_features.astype(np.float32)
        except Exception as e:
            logging.error(f"Lỗi khi trích xuất đặc trưng: {e}")
            return None
    
    def extract_embeddings_for_attendance(self, input_data, is_directory=True):
        """
        Trích xuất đặc trưng từ ảnh trong thư mục hoặc danh sách ảnh và tính embedding trung bình.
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
            
            avg_embedding = np.mean(embeddings, axis=0)
            if np.any(np.isnan(avg_embedding)) or np.any(np.isinf(avg_embedding)):
                logging.error("Embedding trung bình chứa NaN hoặc Inf")
                return None
            
            # Chuẩn hóa embedding trung bình
            norm = np.linalg.norm(avg_embedding)
            if norm == 0:
                logging.error("Norm của embedding trung bình bằng 0")
                return None
            avg_embedding = avg_embedding / norm
            
            logging.info(f"Tính embedding trung bình ML sau {time.time() - start_time:.2f} giây: {processed_images} ảnh, shape={avg_embedding.shape}")
            return avg_embedding.astype(np.float32)
        except Exception as e:
            logging.error(f"Lỗi khi tính embedding trung bình: {e}")
            return None