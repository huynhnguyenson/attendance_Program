from flask import Flask, render_template, request, jsonify, Response, send_file
import cv2
import numpy as np
import sys
import os
import json
from datetime import datetime
import base64
import tempfile
import matplotlib
matplotlib.use('Agg')  # Set backend to Agg for non-interactive plotting

# Add parent directory to path to import existing modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import existing modules
from capture_faces import add_employee_to_db
from attendance import load_employees, process_photos, log_attendance, export_attendance_csv
from ml_face_recognition import MLFaceRecognition, train_from_database
from ensemble_face_recognition import EnsembleFaceRecognition, train_ensemble_from_database
from model_evaluation import generate_evaluation_report, evaluate_model, evaluate_ensemble_model

app = Flask(__name__)

# Khởi tạo mô hình YuNet và SFace
YUNET_MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = "models/face_recognition_sface_2021dec.onnx"

# Connection string
CONNECTION_STRING = "postgresql://antendeeDBsrc_owner:npg_ns9fJOCu5SjP@ep-green-silence-a5r9irlq-pooler.us-east-2.aws.neon.tech/antendeeDBsrc?sslmode=require"

try:
    detector = cv2.FaceDetectorYN_create(YUNET_MODEL_PATH, "", (320, 320), 0.9, 0.3, 5000)
    face_net = cv2.dnn.readNetFromONNX(SFACE_MODEL_PATH)
    print("Khởi tạo các mô hình thành công!")
except Exception as e:
    print(f"Lỗi khi khởi tạo mô hình: {e}")
    detector = None
    face_net = None

# Khởi tạo mô hình ML
knn_model = None
svm_model = None
ensemble_model = None

def init_ml_models():
    global knn_model, svm_model, ensemble_model
    try:
        knn_model = MLFaceRecognition(model_type='knn', detector_path=YUNET_MODEL_PATH)
        svm_model = MLFaceRecognition(model_type='svm', detector_path=YUNET_MODEL_PATH)
        ensemble_model = EnsembleFaceRecognition(detector_path=YUNET_MODEL_PATH)
        print("Khởi tạo các mô hình ML thành công!")
    except Exception as e:
        print(f"Lỗi khi khởi tạo mô hình ML: {e}")
        
# Khởi tạo mô hình ML khi khởi động server
init_ml_models()

@app.route('/')
def index():
    return render_template('index_enhanced.html')

@app.route('/register')
def register():
    return render_template('register_enhanced.html')

@app.route('/attendance')
def attendance():
    return render_template('attendance_enhanced.html')

@app.route('/evaluation')
def evaluation():
    return render_template('evaluation_enhanced.html')

@app.route('/original')
def original_index():
    return render_template('index.html')

@app.route('/original/register')
def original_register():
    return render_template('register.html')

@app.route('/original/attendance')
def original_attendance():
    return render_template('attendance.html')

@app.route('/original/evaluation')
def original_evaluation():
    return render_template('evaluation.html')

@app.route('/api/register', methods=['POST'])
def api_register():
    try:
        data = request.json
        name = data.get('name')
        images = data.get('images', [])
        train_ml = data.get('train_ml', False)
        
        if not name or not images:
            return jsonify({"success": False, "message": "Thiếu tên hoặc hình ảnh"}), 400
        
        # Lưu ảnh tạm thời để xử lý
        photo_paths = []
        temp_dir = tempfile.mkdtemp()
        
        for i, img_data in enumerate(images):
            # Xử lý dữ liệu base64
            if ',' in img_data:
                img_data = img_data.split(',')[1]
            
            img_bytes = base64.b64decode(img_data)
            img_path = os.path.join(temp_dir, f"{name.replace(' ', '_').lower()}_{i}.jpg")
            
            with open(img_path, 'wb') as f:
                f.write(img_bytes)
            
            photo_paths.append(img_path)
        
        # Gọi hàm add_employee_to_db từ capture_faces.py
        add_employee_to_db(name, photo_paths)
        
        # Huấn luyện lại mô hình ML nếu được yêu cầu
        if train_ml:
            train_from_database(CONNECTION_STRING, model_type='knn', detector_path=YUNET_MODEL_PATH)
            train_from_database(CONNECTION_STRING, model_type='svm', detector_path=YUNET_MODEL_PATH)
            # Tải lại mô hình
            init_ml_models()
        
        # Xóa các file tạm
        for path in photo_paths:
            if os.path.exists(path):
                os.remove(path)
        os.rmdir(temp_dir)
        
        return jsonify({"success": True, "message": f"Đã đăng ký nhân viên {name} thành công"})
    
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

@app.route('/api/take-attendance', methods=['POST'])
def api_take_attendance():
    try:
        data = request.json
        images = data.get('images', [])
        method = data.get('method', 'sface')  # sface, knn, svm, ensemble
        
        if not images:
            return jsonify({"success": False, "message": "Không có hình ảnh"}), 400
        
        # Tải thông tin nhân viên cho phương pháp SFace
        employee_ids, employee_names, employee_encodings = [], [], []
        if method == 'sface':
            employee_ids, employee_names, employee_encodings = load_employees()
            
            if not employee_ids:
                return jsonify({"success": False, "message": "Không có nhân viên trong database"}), 400
        
        # Lưu ảnh tạm thời để xử lý
        photo_paths = []
        temp_dir = tempfile.mkdtemp()
        
        for i, img_data in enumerate(images):
            # Xử lý dữ liệu base64
            if ',' in img_data:
                img_data = img_data.split(',')[1]
                
            img_bytes = base64.b64decode(img_data)
            img_path = os.path.join(temp_dir, f"temp_{i}.jpg")
            
            with open(img_path, 'wb') as f:
                f.write(img_bytes)
            
            photo_paths.append(img_path)
        
        # Xử lý nhận diện dựa trên phương pháp
        if method == 'sface':
            employee_id, employee_name = process_photos(
                photo_paths, employee_ids, employee_names, employee_encodings
            )
        elif method == 'knn':
            # Sử dụng mô hình KNN
            from attendance import process_photos_ml
            employee_id, employee_name = process_photos_ml(photo_paths, recognition_method='knn')
        elif method == 'svm':
            # Sử dụng mô hình SVM
            from attendance import process_photos_ml
            employee_id, employee_name = process_photos_ml(photo_paths, recognition_method='svm')
        elif method == 'ensemble':
            # Sử dụng mô hình Ensemble
            from attendance import process_photos_ensemble
            employee_id, employee_name = process_photos_ensemble(photo_paths)
        else:
            # Xóa các file tạm
            for path in photo_paths:
                if os.path.exists(path):
                    os.remove(path)
            os.rmdir(temp_dir)
            return jsonify({"success": False, "message": f"Phương pháp nhận diện không hợp lệ: {method}"}), 400
        
        # Xóa các file tạm
        for path in photo_paths:
            if os.path.exists(path):
                os.remove(path)
        os.rmdir(temp_dir)
        
        if not employee_id or not employee_name:
            return jsonify({
                "success": False, 
                "message": "Không thể nhận diện nhân viên nào"
            }), 404
        
        # Ghi log điểm danh
        timestamp, action = log_attendance(employee_id, employee_name)
        
        if not timestamp:
            return jsonify({
                "success": False, 
                "message": f"Không ghi được log điểm danh cho {employee_name}"
            }), 500
        
        # Xuất báo cáo CSV
        export_attendance_csv()
        
        return jsonify({
            "success": True,
            "message": f"Điểm danh thành công cho {employee_name} sử dụng phương pháp {method.upper()}",
            "employee": {
                "id": employee_id,
                "name": employee_name,
                "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "method": method.upper()
            }
        })
    
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

@app.route('/api/employees', methods=['GET'])
def api_employees():
    try:
        employee_ids, employee_names, _ = load_employees()
        employees = [{"id": id, "name": name} for id, name in zip(employee_ids, employee_names)]
        return jsonify({"success": True, "employees": employees})
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

@app.route('/api/train-ml', methods=['POST'])
def api_train_ml():
    try:
        data = request.json
        model_type = data.get('model_type', 'all')  # 'knn', 'svm', 'all'
        
        success = False
        message = ""
        
        if model_type == 'knn' or model_type == 'all':
            success_knn = train_from_database(CONNECTION_STRING, model_type='knn', detector_path=YUNET_MODEL_PATH)
            message += f"Huấn luyện KNN: {'Thành công' if success_knn else 'Thất bại'}. "
            success = success or success_knn
            
        if model_type == 'svm' or model_type == 'all':
            success_svm = train_from_database(CONNECTION_STRING, model_type='svm', detector_path=YUNET_MODEL_PATH)
            message += f"Huấn luyện SVM: {'Thành công' if success_svm else 'Thất bại'}."
            success = success or success_svm
        
        # Tải lại mô hình
        init_ml_models()
        
        return jsonify({
            "success": success,
            "message": message.strip()
        })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi khi huấn luyện mô hình: {str(e)}"}), 500

@app.route('/api/evaluate-models', methods=['GET'])
def api_evaluate_models():
    try:
        model_types = request.args.getlist('model_types')
        if not model_types:
            model_types = ['knn', 'svm', 'ensemble']
        
        # Tạo thư mục evaluation_reports nếu chưa tồn tại
        output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation_reports")
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Tạo output_dir trong thư mục static để có thể truy cập qua URL
        static_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "evaluation_reports")
        if not os.path.exists(static_output_dir):
            os.makedirs(static_output_dir)
        
        # Gọi hàm generate_evaluation_report với cả hai thư mục
        from model_evaluation import generate_evaluation_report
        evaluation_results = generate_evaluation_report(
            model_types=model_types,
            output_dir=output_dir,
            static_dir=static_output_dir
        )
        
        # Chuyển đổi kết quả để trả về API
        api_results = {}
        for model_type, result in evaluation_results.items():
            api_results[model_type] = {
                'report': result['report'],
                'accuracy': float(result['accuracy'])
            }
        
        return jsonify({
            "success": True,
            "results": api_results,
            "message": "Đã đánh giá mô hình thành công",
            "report_urls": {
                model_type: f"/static/evaluation_reports/{model_type}_report.txt" 
                for model_type in model_types
            }
        })
        
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi khi đánh giá mô hình: {str(e)}"}), 500

@app.route('/api/get-evaluation-report/<model_type>', methods=['GET'])
def api_get_evaluation_report(model_type):
    try:
        if model_type not in ['knn', 'svm', 'ensemble']:
            return jsonify({"success": False, "message": "Loại mô hình không hợp lệ"}), 400
        
        report_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
            "evaluation_reports", 
            f"{model_type}_report.txt"
        )
        
        if not os.path.exists(report_path):
            # Tạo báo cáo nếu chưa có
            if model_type == 'ensemble':
                report, cm, accuracy = evaluate_ensemble_model()
            else:
                report, cm, accuracy = evaluate_model(model_type)
            
            # Lưu báo cáo vào file
            with open(report_path, "w") as f:
                f.write(f"{model_type.upper()} Classification Report:\n")
                f.write(report)
                f.write(f"\nAccuracy: {accuracy:.2%}\n")
        
        return send_file(report_path, mimetype='text/plain')
        
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi khi lấy báo cáo đánh giá: {str(e)}"}), 500

# Additional routes for enhanced interface
@app.route('/api/employees-preview', methods=['GET'])
def api_employees_preview():
    try:
        employee_ids, employee_names, _ = load_employees()
        
        # Create a preview of employees with sample images
        employees_preview = []
        for idx, (emp_id, emp_name) in enumerate(zip(employee_ids, employee_names)):
            # In a real implementation, you'd fetch actual employee photos
            # For now, we'll just return placeholder data
            employees_preview.append({
                "id": emp_id,
                "name": emp_name,
                "photo_url": f"/static/img/employee_{emp_id}.jpg"  # This would be a real path in production
            })
            
            # Limit to 10 employees for preview
            if idx >= 9:
                break
                
        return jsonify({
            "success": True, 
            "total_employees": len(employee_ids),
            "preview": employees_preview
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

@app.route('/api/attendance-stats', methods=['GET'])
def api_attendance_stats():
    try:
        # This would typically query the database for actual stats
        # For demonstration, we'll return placeholder data
        import random
        from datetime import datetime, timedelta
        
        # Generate some mock data for the last 7 days
        today = datetime.now()
        dates = [(today - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(7)]
        dates.reverse()  # Oldest first
        
        check_ins = [random.randint(15, 30) for _ in range(7)]
        check_outs = [random.randint(15, 30) for _ in range(7)]
        
        # Monthly summary
        monthly_stats = {
            "total_employees": random.randint(30, 50),
            "active_employees": random.randint(25, 40),
            "absent_employees": random.randint(0, 10),
            "attendance_rate": random.uniform(85, 98)
        }
        
        # Method usage statistics
        method_usage = {
            "sface": random.randint(100, 200),
            "knn": random.randint(50, 100),
            "svm": random.randint(40, 90),
            "ensemble": random.randint(30, 80)
        }
        
        return jsonify({
            "success": True,
            "daily_stats": {
                "dates": dates,
                "check_ins": check_ins,
                "check_outs": check_outs
            },
            "monthly_stats": monthly_stats,
            "method_usage": method_usage
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

@app.route('/api/model-info', methods=['GET'])
def api_model_info():
    try:
        # In a real implementation, this would return actual model info
        # For now, we'll return placeholder data
        models_info = {
            "sface": {
                "name": "SFace (Deep Learning)",
                "description": "Mô hình deep learning sử dụng mạng neural CNN để trích xuất đặc trưng khuôn mặt.",
                "accuracy": 0.98,
                "speed": "Nhanh",
                "reliability": "Cao",
                "features": ["Deep Learning", "CNN", "Embedding 128 chiều", "Cosine Similarity"]
            },
            "knn": {
                "name": "K-Nearest Neighbors",
                "description": "Thuật toán phân loại dựa trên khoảng cách giữa các điểm dữ liệu trong không gian đặc trưng.",
                "accuracy": 0.85,
                "speed": "Nhanh",
                "reliability": "Trung bình",
                "features": ["HOG Features", "Cosine Distance", "K=3", "Weighted Voting"]
            },
            "svm": {
                "name": "Support Vector Machine",
                "description": "Thuật toán phân loại tìm siêu phẳng tối ưu để phân tách các lớp dữ liệu.",
                "accuracy": 0.88,
                "speed": "Trung bình",
                "reliability": "Cao",
                "features": ["LBP Features", "RBF Kernel", "C=10", "One-vs-Rest"]
            },
            "ensemble": {
                "name": "Ensemble (KNN + SVM)",
                "description": "Phương pháp kết hợp KNN và SVM để tận dụng ưu điểm của cả hai thuật toán.",
                "accuracy": 0.92,
                "speed": "Trung bình",
                "reliability": "Rất cao",
                "features": ["Weighted Voting", "Confidence Scoring", "KNN (0.4) + SVM (0.6)", "Threshold Filtering"]
            }
        }
        
        return jsonify({
            "success": True,
            "models": models_info
        })
    except Exception as e:
        return jsonify({"success": False, "message": f"Lỗi: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
