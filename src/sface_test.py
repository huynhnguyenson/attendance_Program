import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
import os
import shutil
import sys
import traceback
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add src directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))
from src.face_detection.yunet_face_detector import YuNetFaceDetector
from src.attendance_services.sface_service import SFaceService
from src.attendance_services.knn_service import KNNService
from src.attendance_services.svm_service import SVMService
from src.services.database import get_db_connection, init_db
from src.services.extract_embeddings import extract_employee_encodings
from src.services.train_all_models import train_all_models

# Initialize global variables
detector = YuNetFaceDetector()
knn_service = None
sface_service = None
svm_service = None
precomputed_embeddings = {}  # Store embeddings loaded from .npy files
loaded_model_name = None  # Store the name of the loaded model

# Program state
state = "waiting"  # waiting, capturing, selecting_model, selecting_embedding, selecting_distance_metric, recognizing
photos_taken = 0
crop_dir = "attendancePicture"  # Directory for storing cropped images
model = None
embedding_method = None
distance_metric = 'euclidean'  # Default for SFace
employee_id = None
employee_name = None
confidence = 0.0
recognition_status = None  # Recognition status (no_embeddings, no_match, no_data, no_model)
embeddings_extracted = False  # Flag to track if embeddings have been extracted

def log_attendance(employee_id, employee_name):
    """
    Log attendance to the database.
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                current_time = datetime.now()
                current_date = current_time.date()
                if hasattr(employee_id, 'item'):
                    employee_id = int(employee_id.item())
                cursor.execute('''
                    INSERT INTO attendance (employee_id, date, time)
                    VALUES (%s, %s, %s)
                ''', (employee_id, current_date, current_time))
                conn.commit()
                logging.info(f"Attendance logged for {employee_name} at {current_time}")
                return current_time, "present"
    except Exception as e:
        logging.error(f"Error logging attendance: {e}")
        return None, None

def export_attendance_csv():
    """
    Export attendance report to a CSV file.
    """
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                query = '''
                    SELECT e.name, a.time
                    FROM attendance a
                    JOIN employees e ON a.employee_id = e.id
                    ORDER BY a.time
                '''
                cursor.execute(query)
                results = cursor.fetchall()
                df = pd.DataFrame(results, columns=['name', 'time'])
                df = df.dropna(subset=['time'])
                def format_attendance(row):
                    try:
                        time_str = row['time'].strftime('%Y-%m-%d %H:%M:%S') if pd.notna(row['time']) else "undefined"
                        return f"{row['name']} present at {time_str}"
                    except:
                        return f"{row['name']} present (time undefined)"
                df['attendance'] = df.apply(format_attendance, axis=1)
                df = df[['attendance']]
                output_dir = "output"
                os.makedirs(output_dir, exist_ok=True)
                csv_path = os.path.join(output_dir, f"attendance_report_{date.today()}.csv")
                df.to_csv(csv_path, index=False, header=False)
                logging.info(f"Attendance report exported to: {csv_path}")
    except Exception as e:
        logging.error(f"Error exporting CSV: {e}")

def load_embeddings(name="attendance"):
    """
    Load .npy files from vector_database_bunker_for_test and store in precomputed_embeddings.
    """
    global precomputed_embeddings
    bunker_dir = "src/services/vector_database_bunker_for_test"
    embedding_files = {
        'sface': os.path.join(bunker_dir, f"{name}_avg_embedding_sface.npy"),
        'custom': os.path.join(bunker_dir, f"{name}_avg_embedding_ml.npy"),
        'pca': os.path.join(bunker_dir, f"{name}_avg_embedding_reduced_ml.npy")
    }
    
    precomputed_embeddings.clear()
    for method, file_path in embedding_files.items():
        try:
            if os.path.exists(file_path):
                embedding = np.load(file_path)
                if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                    logging.warning(f"Embedding {method.upper()} contains invalid values (NaN or Inf): {file_path}")
                    precomputed_embeddings[method] = None
                else:
                    precomputed_embeddings[method] = embedding
                    logging.info(f"Loaded {method.upper()} embedding from {file_path} (shape: {embedding.shape})")
            else:
                logging.warning(f"File not found: {file_path}")
                precomputed_embeddings[method] = None
        except Exception as e:
            logging.error(f"Error loading {method.upper()} embedding: {e}")
            precomputed_embeddings[method] = None
    
    return any(embedding is not None for embedding in precomputed_embeddings.values())

def initialize_service():
    """
    Initialize the service and perform recognition using loaded embeddings.
    """
    global knn_service, sface_service, svm_service, employee_id, employee_name, confidence, recognition_status, state, loaded_model_name
    start_time = time.time()
    try:
        logging.info(f"Initializing service for model: {model}, embedding: {embedding_method}, distance: {distance_metric}")
        
        # Project root path
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        
        # Map embedding_method to model file prefix
        embedding_map = {
            'sface': 'sface',
            'custom': 'ml',
            'pca': 'reduced_ml'
        }
        model_prefix_map = {
            'knn': 'knn',
            'svm': 'svm'
        }
        
        # Check if embedding is available
        if embedding_method not in precomputed_embeddings or precomputed_embeddings[embedding_method] is None:
            logging.warning(f"No embedding available for {embedding_method.upper()}")
            recognition_status = "no_embeddings"
            state = "waiting"
            employee_id, employee_name = None, None
            loaded_model_name = None
            return
        
        # Initialize service
        if model == 'sface':
            sface_service = SFaceService()
            loaded_model_name = "SFace"
            if not sface_service.employee_ids:
                logging.warning("No employees found in database. Please add employees first.")
                recognition_status = "no_data"
                state = "waiting"
                employee_id, employee_name = None, None
                loaded_model_name = None
                return
        else:
            model_prefix = model_prefix_map.get(model)
            embedding_prefix = embedding_map.get(embedding_method)
            if not model_prefix or not embedding_prefix:
                logging.error(f"Model {model} or embedding_method {embedding_method} not supported")
                recognition_status = "error"
                state = "waiting"
                loaded_model_name = None
                return
            
            model_path = os.path.join(project_root, 'src', 'models', f'{model_prefix}_{embedding_prefix}_model.pkl')
            loaded_model_name = f"{model_prefix}_{embedding_prefix}_model.pkl"
            logging.info(f"Loading model from: {model_path}")
            if not os.path.exists(model_path):
                logging.error(f"Model {model.upper()} not found at {model_path}. Please train the model first.")
                recognition_status = "no_model"
                state = "waiting"
                loaded_model_name = None
                return
            if not os.access(model_path, os.R_OK):
                logging.error(f"No read permission for model at {model_path}. Please run: chmod +r {model_path}")
                recognition_status = "no_model"
                state = "waiting"
                loaded_model_name = None
                return
            
            if model == 'knn':
                knn_service = KNNService(model_path=model_path)
                if not knn_service.load_model(model_path):
                    logging.error(f"Failed to load KNN model from {model_path}")
                    recognition_status = "no_model"
                    state = "waiting"
                    loaded_model_name = None
                    return
            elif model == 'svm':
                svm_service = SVMService(model_dir=os.path.join(project_root, 'src', 'models'))
                if not svm_service.load_model(model_path):
                    logging.error(f"Failed to load SVM model from {model_path}")
                    recognition_status = "no_model"
                    state = "waiting"
                    loaded_model_name = None
                    return
        
        logging.info(f"Service initialized in {time.time() - start_time:.2f} seconds")
        
        # Use loaded embedding
        predict_start = time.time()
        embedding = precomputed_embeddings[embedding_method]
        if model == 'sface':
            logging.info(f"Predicting with SFace (distance: {distance_metric})...")
            employee_id, employee_name, confidence = sface_service.predict(embedding, threshold=0.6, distance_metric=distance_metric)
        else:
            service = knn_service if model == 'knn' else svm_service
            threshold = 0.3 if model == 'knn' and embedding_method == 'custom' else 0.5
            logging.info(f"Predicting with {model.upper()} (threshold={threshold})...")
            employee_id, employee_name, confidence = service.predict(embedding, threshold=threshold)
        logging.info(f"Prediction result: ID={employee_id}, Name={employee_name}, Confidence={confidence:.2f} in {time.time() - predict_start:.2f} seconds")
        if employee_id is None:
            recognition_status = "no_match"
        
        # Log attendance
        if employee_id and employee_name and confidence > 0.5:
            logging.info("Logging attendance...")
            log_start = time.time()
            timestamp, action = log_attendance(employee_id, employee_name)
            logging.info(f"Attendance logged in {time.time() - log_start:.2f} seconds")
            if timestamp:
                logging.info(f"Attendance successful for {employee_name} ({action})!")
            else:
                logging.warning(f"Failed to log attendance for {employee_name}.")
        else:
            logging.warning("Unable to recognize employee for attendance!")
        
        # Export CSV report
        logging.info("Exporting CSV report...")
        export_start = time.time()
        export_attendance_csv()
        logging.info(f"CSV report exported in {time.time() - export_start:.2f} seconds")
        
    except Exception as e:
        logging.error(f"Error initializing service or performing recognition: {e}")
        traceback.print_exc()
        employee_id, employee_name = None, None
        recognition_status = "error"
        state = "waiting"
        loaded_model_name = None

def main():
    global state, photos_taken, model, embedding_method, distance_metric, employee_id, employee_name, confidence, recognition_status, loaded_model_name, embeddings_extracted
    logging.info("Starting attendance program...")
    start_time = time.time()
    try:
        init_db()
        logging.info(f"Database initialized in {time.time() - start_time:.2f} seconds")
    except Exception as e:
        logging.error(f"Error initializing database: {e}")
        traceback.print_exc()
        return
    
    # Initialize camera
    camera_url = 0
    cap = cv2.VideoCapture(camera_url)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        logging.error("Failed to connect to camera!")
        return
    
    # Create attendancePicture directory on startup, avoid FileExistsError
    os.makedirs(crop_dir, exist_ok=True)
    
    logging.info("Press 'T' to start capturing photos, 'q' to exit.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            logging.error("Failed to read frame from camera!")
            break
        
        frame = cv2.flip(frame, 1)
        detector.detector.setInputSize((frame.shape[1], frame.shape[0]))
        
        # Detect faces in all states to draw bounding boxes
        _, faces = detector.detector.detect(frame)
        
        # Display information based on state
        if state == "waiting":
            cv2.putText(frame, "Press 'T' to start attendance capture", 
                        (10, frame.shape[0]-20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        elif state == "capturing":
            cv2.putText(frame, f"Capturing: {photos_taken}/30", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        elif state == "selecting_model":
            cv2.putText(frame, "Select recognition model:", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "1: SFace, 2: KNN, 3: SVM", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "Press 1, 2, or 3", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        elif state == "selecting_embedding":
            cv2.putText(frame, f"Select embedding for {model.upper()}:", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "1: SFace, 2: Custom, 3: PCA", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "Press 1, 2, or 3", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        elif state == "selecting_distance_metric":
            cv2.putText(frame, "Select distance metric for SFace:", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "1: Euclidean, 2: Manhattan, 3: Cosine", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, "Press 1, 2, or 3", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        elif state == "recognizing":
            if employee_name and confidence > 0.5:
                text = f"{employee_name} ({confidence:.2f})"
                color = (0, 255, 0)  # Green
            else:
                if recognition_status == "no_embeddings":
                    text = "Failed to extract embeddings"
                elif recognition_status == "no_data":
                    text = "No employee data available"
                elif recognition_status == "no_model":
                    text = "Model not found"
                else:  # no_match or default
                    text = "No match found"
                color = (0, 0, 255)  # Red
            cv2.putText(frame, text, 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            if loaded_model_name:
                cv2.putText(frame, f"Model: {loaded_model_name}", 
                            (10, frame.shape[0]-90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(frame, "Press 'R' to test another model", 
                        (10, frame.shape[0]-60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(frame, "Press 'T' to recapture, 'q' to exit", 
                        (10, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw bounding boxes and names (if any)
        if faces is not None and len(faces) > 0:
            for face in faces:
                x, y, w, h = face[:4].astype(int)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                if state == "recognizing" and employee_name and confidence > 0.5:
                    cv2.putText(frame, f"{employee_name} ({confidence:.2f})", 
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                elif state == "recognizing":
                    if recognition_status == "no_embeddings":
                        text = "Failed to extract embeddings"
                    elif recognition_status == "no_data":
                        text = "No employee data available"
                    elif recognition_status == "no_model":
                        text = "Model not found"
                    else:
                        text = "No match found"
                    cv2.putText(frame, text, 
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        cv2.imshow('Camera', frame)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            logging.info("Exiting program!")
            break
        
        # Handle state transitions
        if state == "waiting" and key == ord('t'):
            state = "capturing"
            recognition_status = None
            precomputed_embeddings.clear()
            loaded_model_name = None
            embeddings_extracted = False
            # Delete attendancePicture directory if embeddings were previously extracted
            if os.path.exists(crop_dir) and embeddings_extracted:
                shutil.rmtree(crop_dir)
            os.makedirs(crop_dir, exist_ok=True)
            logging.info("Starting photo capture for attendance!")
        
        elif state == "capturing" and faces is not None and len(faces) > 0:
            photos_taken += 1
            face_img, face_path = detector.detect_and_crop(
                frame, target_size=(112, 112), crop_dir=crop_dir, 
                name="attendance", photo_idx=photos_taken
            )
            if face_img is None or face_path is None:
                logging.warning(f"Failed to crop face for photo {photos_taken}")
                photos_taken -= 1
                continue
            
            logging.info(f"Captured and saved photo {photos_taken}/30 to {crop_dir}: {face_path}")
            # Verify saved image
            if os.path.exists(face_path):
                img = cv2.imread(face_path)
                if img is None or img.shape != (112, 112, 3):
                    logging.warning(f"Image {face_path} is invalid or not 112x112")
                    photos_taken -= 1
                    continue
                if np.any(np.isnan(img)) or np.any(np.isinf(img)):
                    logging.warning(f"Image {face_path} contains invalid values (NaN or Inf)")
                    photos_taken -= 1
                    continue
            
            if photos_taken >= 30:
                logging.info("Captured 30 photos!")
                saved_images = [f for f in os.listdir(crop_dir) if f.endswith('.jpg')]
                logging.info(f"Number of images in {crop_dir}: {len(saved_images)}")
                # Extract embeddings after capturing
                if extract_employee_encodings(name="attendance", input_dir=crop_dir):
                    if load_embeddings(name="attendance"):
                        # Train all models to ensure latest models are used
                        logging.info("Starting model training after extracting embeddings...")
                        training_status = train_all_models(output_dir='src/models')
                        logging.info(f"Model training completed: {training_status}")
                        state = "selecting_model"
                        embeddings_extracted = True
                    else:
                        logging.warning("Failed to load embeddings. Returning to waiting state.")
                        state = "waiting"
                        recognition_status = "no_embeddings"
                else:
                    logging.warning("Failed to extract embeddings. Returning to waiting state.")
                    state = "waiting"
                    recognition_status = "no_embeddings"
                photos_taken = 0
        
        elif state == "selecting_model":
            if key == ord('1'):
                model = 'sface'
                embedding_method = 'sface'
                state = "selecting_distance_metric"
                logging.info("Selected model: SFace")
            elif key == ord('2'):
                model = 'knn'
                state = "selecting_embedding"
                logging.info("Selected model: KNN")
            elif key == ord('3'):
                model = 'svm'
                state = "selecting_embedding"
                logging.info("Selected model: SVM")
        
        elif state == "selecting_embedding":
            if key == ord('1'):
                if 'sface' not in precomputed_embeddings or precomputed_embeddings['sface'] is None:
                    logging.warning("SFace embedding not available. Please try again.")
                    continue
                embedding_method = 'sface'
                state = "recognizing"
                logging.info(f"Selected {model.upper()} with SFace Embedding")
                initialize_service()
            elif key == ord('2'):
                if 'custom' not in precomputed_embeddings or precomputed_embeddings['custom'] is None:
                    logging.warning("Custom embedding not available. Please try again.")
                    continue
                embedding_method = 'custom'
                state = "recognizing"
                logging.info(f"Selected {model.upper()} with Custom Embedding")
                initialize_service()
            elif key == ord('3'):
                if 'pca' not in precomputed_embeddings or precomputed_embeddings['pca'] is None:
                    logging.warning("PCA embedding not available. Please try again.")
                    continue
                embedding_method = 'pca'
                state = "recognizing"
                logging.info(f"Selected {model.upper()} with PCA Embedding")
                initialize_service()
        
        elif state == "selecting_distance_metric":
            if key == ord('1'):
                distance_metric = 'euclidean'
                state = "recognizing"
                logging.info("Selected distance: Euclidean")
                initialize_service()
            elif key == ord('2'):
                distance_metric = 'manhattan'
                state = "recognizing"
                logging.info("Selected distance: Manhattan")
                initialize_service()
            elif key == ord('3'):
                distance_metric = 'cosine'
                state = "recognizing"
                logging.info("Selected distance: Cosine")
                initialize_service()
        
        elif state == "recognizing":
            if key == ord('r') or key == ord('R'):
                state = "selecting_model"
                employee_id = None
                employee_name = None
                confidence = 0.0
                recognition_status = None
                loaded_model_name = None
                logging.info("Returned to model selection to test another model!")
            elif key == ord('t') or key == ord('T'):
                state = "waiting"
                photos_taken = 0
                employee_id = None
                employee_name = None
                confidence = 0.0
                recognition_status = None
                precomputed_embeddings.clear()
                loaded_model_name = None
                embeddings_extracted = False
                logging.info("Returned to waiting state to recapture!")
                # Delete directory to capture new photos
                if os.path.exists(crop_dir):
                    shutil.rmtree(crop_dir)
                os.makedirs(crop_dir, exist_ok=True)
    
    # Cleanup
    export_attendance_csv()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()