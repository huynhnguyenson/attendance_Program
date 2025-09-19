import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog, graycomatrix, graycoprops

class MLCustomEmbedding:
    """
    Class trích xuất đặc trưng khuôn mặt cho các mô hình ML (KNN, SVM).
    """
    
    def __init__(self):
        """Khởi tạo đối tượng trích xuất đặc trưng."""
        pass
    
    def preprocess_face(self, image, target_size=(128, 128)):
        """
        Tiền xử lý ảnh khuôn mặt.

        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào BGR.
        target_size : tuple
            Kích thước mục tiêu (width, height), mặc định (128, 128).

        Returns:
        --------
        gray_face : numpy.ndarray
            Ảnh grayscale đã xử lý.
        color_face : numpy.ndarray
            Ảnh màu đã xử lý.
        """
        try:
            # Kiểm tra ảnh grayscale
            if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
            # Chuẩn hóa màu sắc
            face_img_normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            
            # Áp dụng CLAHE cho kênh L (lightness)
            lab = cv2.cvtColor(face_img_normalized, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l)
            limg = cv2.merge((cl, a, b))
            enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            
            # Áp dụng bộ lọc Bilateral
            filtered_img = cv2.bilateralFilter(enhanced_img, 9, 75, 75)
            
            # Chuyển sang grayscale
            gray_face = cv2.cvtColor(filtered_img, cv2.COLOR_BGR2GRAY)
            
            # Resize ảnh
            gray_face = cv2.resize(gray_face, target_size, interpolation=cv2.INTER_AREA)
            filtered_img = cv2.resize(filtered_img, target_size, interpolation=cv2.INTER_AREA)
            
            return gray_face, filtered_img
        except Exception as e:
            print(f"Lỗi khi tiền xử lý ảnh: {e}")
            return None, None
    
    def extract_embedding(self, image):
        """
        Trích xuất đặc trưng từ ảnh khuôn mặt.

        Parameters:
        -----------
        image : numpy.ndarray
            Ảnh đầu vào BGR hoặc grayscale, kích thước 128x128.

        Returns:
        --------
        features : numpy.ndarray
            Vector đặc trưng của khuôn mặt, None nếu lỗi.
        """
        try:
            # Tiền xử lý ảnh
            gray_face, color_face = self.preprocess_face(image)
            if gray_face is None or color_face is None:
                print("Không thể tiền xử lý ảnh")
                return None
            
            # 1. Đặc trưng LBP
            lbp_features = []
            for radius in [1, 2, 3]:
                n_points = 8 * radius
                lbp = local_binary_pattern(gray_face, n_points, radius, method="uniform")
                lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), 
                                        range=(0, n_points + 2))
                lbp_hist = lbp_hist.astype("float")
                lbp_hist /= (lbp_hist.sum() + 1e-7)
                lbp_features.append(lbp_hist)
            lbp_features = np.concatenate(lbp_features)
            
            # 2. Đặc trưng HOG
            hog_features_gray = hog(
                gray_face, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), block_norm='L2-Hys'
            )
            b, g, r = cv2.split(color_face)
            hog_features_color = []
            for channel in [b, g, r]:
                hog_channel = hog(
                    channel, orientations=9, pixels_per_cell=(16, 16),
                    cells_per_block=(2, 2), block_norm='L2-Hys'
                )
                hog_features_color.append(hog_channel)
            hog_features = np.concatenate([hog_features_gray] + hog_features_color)
            
            # 3. Đặc trưng Haralick
            distances = [1, 2, 3]
            angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
            haralick_features = []
            gray_face_32 = (gray_face / 8).astype(np.uint8)
            glcm = graycomatrix(gray_face_32, distances=distances, angles=angles, 
                               symmetric=True, normed=True)
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
                haralick_features.append(graycoprops(glcm, prop).flatten())
            haralick_features = np.concatenate(haralick_features)
            
            # 4. Đặc trưng màu sắc
            hsv_face = cv2.cvtColor(color_face, cv2.COLOR_BGR2HSV)
            color_features = []
            for channel in cv2.split(hsv_face):
                hist = cv2.calcHist([channel], [0], None, [32], [0, 256])
                hist = hist.flatten() / np.sum(hist)
                color_features.append(hist)
            color_features = np.concatenate(color_features)
            
            # 5. Đặc trưng pixel
            gray_downsampled = cv2.resize(gray_face, (32, 32), interpolation=cv2.INTER_AREA)
            pixel_features = gray_downsampled.flatten() / 255.0
            
            # Kết hợp đặc trưng
            all_features = [
                lbp_features * 2.0,
                hog_features * 1.5,
                haralick_features * 0.8,
                color_features * 1.2,
                pixel_features * 0.5
            ]
            combined_features = np.concatenate(all_features)
            
            # Chuẩn hóa
            norm = np.linalg.norm(combined_features)
            if norm > 0:
                combined_features = combined_features / norm
            return combined_features
        except Exception as e:
            print(f"Lỗi khi trích xuất đặc trưng: {e}")
            return None
    
    def add_employee_to_db(self, name, photo_paths, conn):
        """
        Thêm nhân viên vào database với đặc trưng ML.

        Parameters:
        -----------
        name : str
            Tên nhân viên.
        photo_paths : list
            Danh sách đường dẫn ảnh đã cắt (128x128).
        conn : psycopg2.connection
            Kết nối database.

        Returns:
        --------
        employee_id : int or None
            ID của nhân viên được thêm vào.
        """
        try:
            embeddings = []
            for photo_path in photo_paths:
                image = cv2.imread(photo_path)
                if image is None:
                    print(f"Không thể đọc ảnh {photo_path}")
                    continue
                embedding = self.extract_embedding(image)
                if embedding is not None:
                    embeddings.append(embedding)
            
            if not embeddings:
                print("Không trích xuất được đặc trưng từ bất kỳ ảnh nào")
                return None
            
            # Tính trung bình embedding
            avg_embedding = np.mean(embeddings, axis=0)
            
            # Lưu vào database
            with conn.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO employees (name, face_encoding, embedding_model) VALUES (%s, %s, %s) RETURNING id",
                    (name, avg_embedding.tobytes(), 'ml_custom')
                )
                employee_id = cursor.fetchone()[0]
                conn.commit()
                print(f"Đã thêm nhân viên {name} với ID {employee_id}")
                return employee_id
        except Exception as e:
            print(f"Lỗi khi thêm nhân viên: {e}")
            conn.rollback()
            return None