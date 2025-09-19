import os
import sys
import shutil
import numpy as np
import logging
from pathlib import Path

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Thêm thư mục src vào path (giả sử file ở src/services)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from embedding.ml_custom_embedding import MLCustomEmbedding  # Đường dẫn tương đối từ src
from embedding.sface_embedding import SFaceEmbedding
from embedding.reduced_ml_embedding import ReducedMLCustomEmbedding

def extract_employee_encodings(name, input_dir="crop_employees"):
    """
    Nhận name và thư mục ảnh crop_employees.
    - Tính embedding và lưu 3 file npy.
    - Xóa thư mục crop_employees sau khi lưu thành công.
    Trả về True nếu thành công, False nếu lỗi.
    """
    # Đường dẫn thư mục lưu npy
    bunker_dir = "src/services/vector_database_bunker_for_test"
    os.makedirs(bunker_dir, exist_ok=True)
    output_file_ml = os.path.join(bunker_dir, f"{name}_avg_embedding_ml.npy")
    output_file_sface = os.path.join(bunker_dir, f"{name}_avg_embedding_sface.npy")
    output_file_reduced_ml = os.path.join(bunker_dir, f"{name}_avg_embedding_reduced_ml.npy")

    # Kiểm tra thư mục đầu vào
    if not os.path.exists(input_dir):
        logging.error(f"Thư mục {input_dir} không tồn tại.")
        return False

    # Khởi tạo các embedder
    logging.info("Khởi tạo các embedder...")
    try:
        ml_embedder = MLCustomEmbedding()
        sface_embedder = SFaceEmbedding(model_path="src/models/face_recognition_sface_2021dec.onnx")
        reduced_ml_embedder = ReducedMLCustomEmbedding()
    except Exception as e:
        logging.error(f"Lỗi khởi tạo embedder: {e}")
        return False

    # Trích xuất và lưu embedding
    logging.info(f"Bắt đầu trích xuất embedding từ {input_dir}...")
    
    # MLCustomEmbedding
    avg_embedding_ml = ml_embedder.extract_embeddings_for_attendance(input_dir, is_directory=True)
    if avg_embedding_ml is None:
        logging.error("Không thể tính embedding từ MLCustomEmbedding.")
        return False
    np.save(output_file_ml, avg_embedding_ml)
    logging.info(f"Đã lưu embedding ML: {output_file_ml}")

    # SFaceEmbedding
    avg_embedding_sface = sface_embedder.extract_embeddings_for_attendance(input_dir, is_directory=True)
    if avg_embedding_sface is None:
        logging.error("Không thể tính embedding từ SFaceEmbedding.")
        return False
    np.save(output_file_sface, avg_embedding_sface)
    logging.info(f"Đã lưu embedding SFace: {output_file_sface}")

    # ReducedMLCustomEmbedding
    avg_embedding_reduced_ml = reduced_ml_embedder.extract_embeddings_for_attendance(input_dir, is_directory=True)
    if avg_embedding_reduced_ml is None:
        logging.error("Không thể tính embedding từ ReducedMLCustomEmbedding.")
        return False
    np.save(output_file_reduced_ml, avg_embedding_reduced_ml)
    logging.info(f"Đã lưu embedding Reduced ML: {output_file_reduced_ml}")

    # Xóa thư mục crop_employees sau khi lưu thành công
    try:
        shutil.rmtree(input_dir)
        logging.info(f"Đã xóa thư mục {input_dir}")
    except Exception as e:
        logging.error(f"Lỗi xóa thư mục {input_dir}: {e}")
        # Không return False vì lưu file npy đã thành công, chỉ log lỗi

    return True