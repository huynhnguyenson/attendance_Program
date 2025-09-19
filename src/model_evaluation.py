import cv2
import numpy as np
import psycopg2
import io
from PIL import Image
import os
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from ml_face_recognition import MLFaceRecognition
from ensemble_face_recognition import EnsembleFaceRecognition
import pandas as pd

# Connection string từ Neon PostgreSQL
CONNECTION_STRING = "postgresql://antendeeDBsrc_owner:npg_ns9fJOCu5SjP@ep-green-silence-a5r9irlq-pooler.us-east-2.aws.neon.tech/antendeeDBsrc?sslmode=require"
# Đường dẫn tới mô hình YuNet
YUNET_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"

def load_data_from_database(connection_string):
    """
    Tải dữ liệu từ database để đánh giá mô hình
    
    Parameters:
    -----------
    connection_string : str
        Connection string tới PostgreSQL database
        
    Returns:
    --------
    images : list
        Danh sách các ảnh khuôn mặt đã xử lý
    labels : list
        Danh sách nhãn (id nhân viên) tương ứng
    label_names : dict
        Dictionary ánh xạ từ id sang tên nhân viên
    """
    try:
        # Khởi tạo detector để xử lý ảnh
        detector = cv2.FaceDetectorYN_create(YUNET_MODEL_PATH, "", (320, 320), 0.9, 0.3, 5000)
        
        # Kết nối database
        conn = psycopg2.connect(connection_string)
        cursor = conn.cursor()
        
        # Truy vấn lấy ảnh, id và tên nhân viên
        cursor.execute("SELECT id, name, photo FROM employees")
        rows = cursor.fetchall()
        
        if not rows:
            print("Không có dữ liệu nhân viên trong database")
            return [], [], {}
        
        images = []
        labels = []
        label_names = {}
        
        # Xử lý từng nhân viên
        for employee_id, employee_name, photo_blob in rows:
            # Lưu tên nhân viên
            label_names[employee_id] = employee_name
            
            # Chuyển đổi blob thành ảnh
            photo_bytes = bytes(photo_blob)
            image = Image.open(io.BytesIO(photo_bytes))
            image = np.array(image)
            
            # Phát hiện khuôn mặt
            height, width = image.shape[:2]
            detector.setInputSize((width, height))
            _, faces = detector.detect(image)
            
            if faces is None or len(faces) == 0:
                print(f"Không tìm thấy khuôn mặt trong ảnh của nhân viên ID {employee_id}")
                continue
            
            # Lấy khuôn mặt đầu tiên
            face = faces[0]
            x, y, w, h = face[:4].astype(int)
            
            # Mở rộng vùng khuôn mặt
            padding = int(0.2 * max(w, h))
            x = max(0, x - padding//2)
            y = max(0, y - padding//2)
            w = min(width - x, w + padding)
            h = min(height - y, h + padding)
            
            # Cắt và resize khuôn mặt
            face_img = image[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (112, 112), interpolation=cv2.INTER_AREA)
            
            # Chuyển sang grayscale
            gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
            
            # Cân bằng histogram
            gray_face = cv2.equalizeHist(gray_face)
            
            # Chuẩn hóa độ sáng và độ tương phản
            normalized_face = cv2.normalize(gray_face, None, 0, 255, cv2.NORM_MINMAX)
            
            # Áp dụng bộ lọc Gaussian để làm mịn ảnh và giảm nhiễu
            blurred_face = cv2.GaussianBlur(normalized_face, (5, 5), 0)
            
            # Thêm vào danh sách
            images.append(blurred_face)
            labels.append(employee_id)
            
            # Tạo các phiên bản biến đổi để tăng số lượng dữ liệu
            # Xoay ảnh
            for angle in [-10, -5, 5, 10]:
                h, w = blurred_face.shape[:2]
                M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
                rotated = cv2.warpAffine(blurred_face, M, (w, h))
                images.append(rotated)
                labels.append(employee_id)
            
            # Thay đổi độ sáng
            for brightness in [0.8, 1.2]:
                bright_img = cv2.convertScaleAbs(blurred_face, alpha=brightness)
                images.append(bright_img)
                labels.append(employee_id)
            
            print(f"Đã xử lý nhân viên ID {employee_id}: {employee_name}")
        
        # Đóng kết nối
        cursor.close()
        conn.close()
        
        print(f"Đã tải {len(images)} mẫu từ {len(label_names)} nhân viên")
        return images, labels, label_names
        
    except Exception as e:
        print(f"Lỗi khi tải dữ liệu từ database: {e}")
        return [], [], {}

def extract_features(model, images):
    """
    Trích xuất đặc trưng cho tất cả ảnh sử dụng mô hình đã cho
    
    Parameters:
    -----------
    model : MLFaceRecognition
        Mô hình ML Face Recognition
    images : list
        Danh sách các ảnh khuôn mặt
        
    Returns:
    --------
    features : list
        Danh sách các vector đặc trưng
    """
    features = []
    for img in images:
        feature = model.extract_features(img)
        if feature is not None:
            features.append(feature)
        else:
            features.append(np.zeros(1))  # Placeholder cho ảnh không trích xuất được đặc trưng
    
    return features

def evaluate_model(model_type='knn', test_size=0.2, random_state=42):
    """
    Đánh giá mô hình KNN hoặc SVM và tạo classification report
    
    Parameters:
    -----------
    model_type : str, default='knn'
        Loại mô hình ML, 'knn' hoặc 'svm'
    test_size : float, default=0.2
        Tỷ lệ dữ liệu test
    random_state : int, default=42
        Random seed cho train_test_split
        
    Returns:
    --------
    report : str
        Classification report
    cm : numpy.ndarray
        Confusion matrix
    accuracy : float
        Độ chính xác
    """
    # Tải dữ liệu từ database
    images, labels, label_names = load_data_from_database(CONNECTION_STRING)
    
    if not images:
        return "Không có dữ liệu để đánh giá", None, 0.0
    
    # Khởi tạo mô hình
    model = MLFaceRecognition(model_type=model_type, detector_path=YUNET_MODEL_PATH)
    
    # Chia dữ liệu thành tập train và test
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    print(f"Train set: {len(X_train)} mẫu")
    print(f"Test set: {len(X_test)} mẫu")
    
    # Huấn luyện mô hình
    print(f"Huấn luyện mô hình {model_type.upper()}...")
    model.train(X_train, y_train)
    
    # Trích xuất đặc trưng cho tập test
    print("Đánh giá mô hình trên tập test...")
    y_pred = []
    y_true = []
    
    for i, (img, true_label) in enumerate(zip(X_test, y_test)):
        predicted_label, confidence = model.predict(img, threshold=0.1)  # Ngưỡng thấp để có nhiều dự đoán hơn
        
        if predicted_label is not None:
            y_pred.append(predicted_label)
            y_true.append(true_label)
        else:
            # Ghi nhận là dự đoán không đúng
            y_pred.append(-1)  # Giá trị đặc biệt cho "không nhận diện được"
            y_true.append(true_label)
    
    # Tìm tất cả các lớp duy nhất trong dữ liệu
    all_classes = set(y_true)
    if -1 in y_pred:  # Loại bỏ lớp -1 (không nhận diện được) khỏi danh sách lớp
        pred_classes = set([y for y in y_pred if y != -1])
    else:
        pred_classes = set(y_pred)
    
    # Lấy tất cả các lớp duy nhất
    unique_classes = sorted(all_classes.union(pred_classes))
    
    # Chuyển đổi nhãn sang tên nhân viên cho báo cáo
    target_names = [label_names.get(label, f"ID {label}") for label in unique_classes]
    
    # Tính toán các metric
    accuracy = accuracy_score([y for y in y_true if y in y_pred], [y for y, t in zip(y_pred, y_true) if t in y_pred])
    report = classification_report(y_true, y_pred, labels=unique_classes, target_names=target_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=unique_classes)
    
    return report, cm, accuracy

def evaluate_ensemble_model(test_size=0.2, random_state=42):
    """
    Đánh giá mô hình Ensemble và tạo classification report
    
    Parameters:
    -----------
    test_size : float, default=0.2
        Tỷ lệ dữ liệu test
    random_state : int, default=42
        Random seed cho train_test_split
        
    Returns:
    --------
    report : str
        Classification report
    cm : numpy.ndarray
        Confusion matrix
    accuracy : float
        Độ chính xác
    """
    # Tải dữ liệu từ database
    images, labels, label_names = load_data_from_database(CONNECTION_STRING)
    
    if not images:
        return "Không có dữ liệu để đánh giá", None, 0.0
    
    # Khởi tạo mô hình Ensemble
    model = EnsembleFaceRecognition(detector_path=YUNET_MODEL_PATH)
    
    # Chia dữ liệu thành tập train và test
    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    
    print(f"Train set: {len(X_train)} mẫu")
    print(f"Test set: {len(X_test)} mẫu")
    
    # Huấn luyện mô hình
    print("Huấn luyện mô hình Ensemble...")
    model.train(X_train, y_train)
    
    # Đánh giá mô hình
    print("Đánh giá mô hình Ensemble trên tập test...")
    y_pred = []
    y_true = []
    
    for i, (img, true_label) in enumerate(zip(X_test, y_test)):
        predicted_label, confidence = model.predict(img, threshold=0.1)  # Ngưỡng thấp để có nhiều dự đoán hơn
        
        if predicted_label is not None:
            y_pred.append(predicted_label)
            y_true.append(true_label)
        else:
            # Ghi nhận là dự đoán không đúng
            y_pred.append(-1)  # Giá trị đặc biệt cho "không nhận diện được"
            y_true.append(true_label)
    
    # Tìm tất cả các lớp duy nhất trong dữ liệu
    all_classes = set(y_true)
    if -1 in y_pred:  # Loại bỏ lớp -1 (không nhận diện được) khỏi danh sách lớp
        pred_classes = set([y for y in y_pred if y != -1])
    else:
        pred_classes = set(y_pred)
    
    # Lấy tất cả các lớp duy nhất
    unique_classes = sorted(all_classes.union(pred_classes))
    
    # Chuyển đổi nhãn sang tên nhân viên cho báo cáo
    target_names = [label_names.get(label, f"ID {label}") for label in unique_classes]
    
    # Tính toán các metric
    accuracy = accuracy_score([y for y in y_true if y in y_pred], [y for y, t in zip(y_pred, y_true) if t in y_pred])
    report = classification_report(y_true, y_pred, labels=unique_classes, target_names=target_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=unique_classes)
    
    return report, cm, accuracy

def plot_confusion_matrix(cm, labels, title='Confusion Matrix', save_path=None):
    """
    Vẽ và lưu confusion matrix
    
    Parameters:
    -----------
    cm : numpy.ndarray
        Confusion matrix
    labels : list
        Danh sách tên các nhãn
    title : str, default='Confusion Matrix'
        Tiêu đề của biểu đồ
    save_path : str, default=None
        Đường dẫn để lưu biểu đồ
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        Đối tượng biểu đồ
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Dự đoán')
    plt.ylabel('Thực tế')
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Đã lưu biểu đồ tại: {save_path}")
    
    return plt.gcf()

def generate_evaluation_report(model_types=['knn', 'svm', 'ensemble'], output_dir="evaluation_reports", static_dir=None):
    """
    Tạo báo cáo đánh giá cho các loại mô hình
    
    Parameters:
    -----------
    model_types : list, default=['knn', 'svm', 'ensemble']
        Danh sách các loại mô hình cần đánh giá
    output_dir : str, default="evaluation_reports"
        Thư mục để lưu các báo cáo đánh giá
    static_dir : str, default=None
        Thư mục static để lưu bản sao của các báo cáo cho web access
        
    Returns:
    --------
    reports : dict
        Dictionary chứa báo cáo đánh giá cho từng loại mô hình
    """
    # Tạo thư mục output nếu chưa tồn tại
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Tạo thư mục static nếu được cung cấp
    if static_dir and not os.path.exists(static_dir):
        os.makedirs(static_dir)
    
    # Dictionary lưu kết quả
    reports = {}
    
    # Đánh giá từng loại mô hình
    for model_type in model_types:
        print(f"\n===== Đánh giá mô hình {model_type.upper()} =====")
        
        if model_type == 'ensemble':
            report, cm, accuracy = evaluate_ensemble_model()
        else:
            report, cm, accuracy = evaluate_model(model_type)
        
        # Lưu kết quả
        reports[model_type] = {
            'report': report,
            'confusion_matrix': cm,
            'accuracy': accuracy
        }
        
        # In báo cáo ra console
        print(f"\n{model_type.upper()} Classification Report:")
        print(report)
        print(f"Accuracy: {accuracy:.2%}")
        
        # Lưu báo cáo vào file
        with open(os.path.join(output_dir, f"{model_type}_report.txt"), "w") as f:
            f.write(f"{model_type.upper()} Classification Report:\n")
            f.write(report)
            f.write(f"\nAccuracy: {accuracy:.2%}\n")
        
        # Nếu có thư mục static, lưu bản sao ở đó
        if static_dir:
            with open(os.path.join(static_dir, f"{model_type}_report.txt"), "w") as f:
                f.write(f"{model_type.upper()} Classification Report:\n")
                f.write(report)
                f.write(f"\nAccuracy: {accuracy:.2%}\n")
        
        # Vẽ và lưu confusion matrix nếu có
        if cm is not None and cm.size > 1:
            # Tải dữ liệu từ database để lấy tên nhãn
            _, _, label_names = load_data_from_database(CONNECTION_STRING)
            
            # Danh sách tên các nhãn dùng trong confusion matrix
            cm_labels = [label_names.get(label, f"ID {label}") for label in sorted(label_names.keys())]
            
            # Vẽ và lưu confusion matrix
            cm_fig = plot_confusion_matrix(
                cm, 
                cm_labels, 
                title=f'Confusion Matrix - {model_type.upper()}',
                save_path=os.path.join(output_dir, f"{model_type}_confusion_matrix.png")
            )
            
            # Lưu bản sao vào thư mục static nếu được chỉ định
            if static_dir:
                plt.figure(cm_fig.number)
                plt.savefig(os.path.join(static_dir, f"{model_type}_confusion_matrix.png"), bbox_inches='tight')
    
    # Tạo bảng so sánh các mô hình
    if reports:
        comparison = {
            'Model': [],
            'Accuracy': []
        }
        
        for model_type, results in reports.items():
            comparison['Model'].append(model_type.upper())
            comparison['Accuracy'].append(results['accuracy'])
        
        # Tạo DataFrame và lưu
        df = pd.DataFrame(comparison)
        df.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)
        
        # Vẽ biểu đồ so sánh
        plt.figure(figsize=(10, 6))
        sns.barplot(x='Model', y='Accuracy', data=df)
        plt.title('So sánh độ chính xác giữa các mô hình')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        plt.savefig(os.path.join(output_dir, "model_comparison.png"), bbox_inches='tight')
        
        # Lưu bản sao vào thư mục static nếu được chỉ định
        if static_dir:
            plt.savefig(os.path.join(static_dir, "model_comparison.png"), bbox_inches='tight')
        
        print(f"\nBáo cáo so sánh các mô hình:")
        print(df)
    
    return reports

if __name__ == "__main__":
    generate_evaluation_report()