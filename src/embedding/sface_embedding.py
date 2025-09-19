import cv2
import numpy as np
import os
import time
import logging

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SFaceEmbedding:
    """Lớp trích xuất embedding bằng SFace."""
    
    def __init__(self, model_path="src/models/face_recognition_sface_2021dec.onnx"):
        """Khởi tạo mô hình SFace."""
        start_time = time.time()
        try:
            self.face_net = cv2.dnn.readNetFromONNX(model_path)
            logging.info(f"Đã khởi tạo SFaceEmbedding sau {time.time() - start_time:.2f} giây")
        except Exception as e:
            logging.error(f"Không thể khởi tạo mô hình SFace: {e}")
            raise
    
    def extract_embedding(self, color_face):
        """
        Trích xuất embedding từ một ảnh khuôn mặt (112x112, BGR).
        """
        start_time = time.time()
        try:
            if color_face is None or color_face.shape != (112, 112, 3):
                logging.error("Ảnh khuôn mặt không hợp lệ: yêu cầu kích thước 112x112, 3 kênh BGR")
                return None
            
            blob = cv2.dnn.blobFromImage(color_face, 1.0/255, (112, 112), (0, 0, 0), swapRB=True)
            self.face_net.setInput(blob)
            embedding = self.face_net.forward().flatten()
            
            if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                logging.error("Embedding chứa NaN hoặc Inf")
                return None
            
            # Chuẩn hóa embedding
            norm = np.linalg.norm(embedding)
            if norm == 0:
                logging.error("Norm của embedding bằng 0")
                return None
            embedding = embedding / norm
            
            logging.info(f"Trích xuất embedding SFace sau {time.time() - start_time:.2f} giây: shape={embedding.shape}")
            return embedding.astype(np.float32)
        except Exception as e:
            logging.error(f"Lỗi khi trích xuất embedding: {e}")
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
                logging.error("Không trích xuất được embedding từ bất kỳ ảnh nào")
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
            
            logging.info(f"Tính embedding trung bình SFace sau {time.time() - start_time:.2f} giây: {processed_images} ảnh, shape={avg_embedding.shape}")
            return avg_embedding.astype(np.float32)
        except Exception as e:
            logging.error(f"Lỗi khi tính embedding trung bình: {e}")
            return None