def process_photos_ensemble(photo_paths, threshold=0.1):
    """
    Xử lý nhận diện sử dụng thuật toán Ensemble
    
    Parameters:
    -----------
    photo_paths : list
        Danh sách đường dẫn ảnh cần xử lý
    threshold : float
        Ngưỡng tin cậy để chấp nhận kết quả nhận diện
        
    Returns:
    --------
    employee_id : int or None
        ID nhân viên được nhận diện, None nếu không tìm thấy
    employee_name : str or None
        Tên nhân viên được nhận diện, None nếu không tìm thấy
    """
    global ensemble_face_recognizer
    
    # Khởi tạo mô hình Ensemble nếu chưa có
    if ensemble_face_recognizer is None:
        ensemble_face_recognizer = EnsembleFaceRecognition(detector_path=YUNET_MODEL_PATH)
    
    # Tải danh sách nhân viên để ánh xạ ID sang tên
    employee_ids, employee_names, _ = load_employees()
    id_to_name = {id: name for id, name in zip(employee_ids, employee_names)}
    
    matches = {}
    
    for photo_path in photo_paths:
        try:
            print(f"Xử lý ảnh {photo_path}...")
            image = cv2.imread(photo_path)
            if image is None:
                print(f"Không thể đọc ảnh {photo_path}")
                continue
            
            # Dự đoán nhân viên
            employee_id, confidence = ensemble_face_recognizer.predict(image, threshold=threshold)
            
            if employee_id is not None:
                if employee_id not in matches:
                    matches[employee_id] = 0
                # Tăng điểm dựa trên độ tin cậy để cải thiện khả năng nhận diện
                matches[employee_id] += 1 + confidence  # Kết hợp số lần khớp và độ tin cậy
                employee_name = id_to_name.get(employee_id, f"Unknown-{employee_id}")
                print(f"Ảnh {photo_path} khớp với {employee_name} (độ tin cậy: {confidence:.2f})")
            else:
                print(f"Ảnh {photo_path} không khớp với ai (độ tin cậy thấp)")
                
        except Exception as e:
            print(f"Lỗi khi xử lý {photo_path}: {e}")
    
    # Tìm nhân viên có số lần khớp cao nhất
    if not matches:
        print("Không nhận diện được nhân viên nào!")
        return None, None
    
    best_employee_id = max(matches, key=matches.get)
    best_count = matches[best_employee_id]
    if best_count < 1:  # Chỉ cần khớp với ít nhất 1 ảnh là đủ
        print(f"Không đủ ảnh khớp cho nhân viên ID {best_employee_id} ({best_count}/{len(photo_paths)})")
        return None, None
    
    best_employee_name = id_to_name.get(best_employee_id, f"Unknown-{best_employee_id}")
    print(f"Nhận diện nhân viên: {best_employee_name} với {best_count} ảnh khớp")
    
    # Chuyển đổi sang Python int nếu là numpy.int64
    if hasattr(best_employee_id, 'item'):
        best_employee_id = int(best_employee_id)
        
    return best_employee_id, best_employee_name