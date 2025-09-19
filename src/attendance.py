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
import joblib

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

# Initialize global variables
detector = YuNetFaceDetector()
precomputed_embeddings = {}  # Store embeddings loaded from .npy files
all_predictions = {}  # Store all prediction results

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
        'ml': os.path.join(bunker_dir, f"{name}_avg_embedding_ml.npy"),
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
    
    return all(emb is not None for emb in precomputed_embeddings.values())

def perform_all_predictions():
    """
    Load all 6 models with exact names and perform predictions using the 3 loaded embeddings.
    Returns a dictionary with prediction results for each model-embedding combination.
    """
    global all_predictions
    models_dir = 'src/models'
    results = {}
    
    # Load SFace (uses sface embedding, connects to DB)
    if precomputed_embeddings.get('sface') is not None:
        try:
            sface_service = SFaceService()
            eid, name, conf = sface_service.predict(
                precomputed_embeddings['sface'], threshold=0.6, distance_metric=distance_metric
            )
            results['sface'] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
            logging.info(f"SFace prediction: {name or 'No match'} (conf: {conf:.4f})")
        except Exception as e:
            logging.error(f"SFace prediction error: {e}")
            results['sface'] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
    else:
        results['sface'] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
    
    # Define exact model paths
    model_paths = {
        'knn_sface': os.path.join(models_dir, 'knn_sface_model.pkl'),
        'knn_ml': os.path.join(models_dir, 'knn_ml_model.pkl'),
        'knn_pca': os.path.join(models_dir, 'knn_pca_model.pkl'),
        'svm_sface': os.path.join(models_dir, 'svm_sface_model.pkl'),
        'svm_ml': os.path.join(models_dir, 'svm_ml_model.pkl'),
        'svm_pca': os.path.join(models_dir, 'svm_pca_model.pkl')
    }
    
    # Mapping of model to embedding
    model_to_embedding = {
        'knn_sface': 'sface',
        'knn_ml': 'ml',
        'knn_pca': 'pca',
        'svm_sface': 'sface',
        'svm_ml': 'ml',
        'svm_pca': 'pca'
    }
    
    # Load and predict with KNN models
    for model_key, model_path in {k: v for k, v in model_paths.items() if 'knn' in k}.items():
        emb_key = model_to_embedding[model_key]
        if os.path.exists(model_path) and precomputed_embeddings.get(emb_key) is not None:
            try:
                knn_service = KNNService(model_path=model_path)
                if knn_service.load_model(model_path):
                    eid, name, conf = knn_service.predict(precomputed_embeddings[emb_key], threshold=0.3)
                    results[model_key] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
                    logging.info(f"{model_key.upper()} prediction: {name or 'No match'} (conf: {conf:.4f})")
                else:
                    results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
                    logging.warning(f"Failed to load {model_key} model")
            except Exception as e:
                logging.error(f"{model_key} prediction error: {e}")
                results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
        else:
            results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
            logging.warning(f"{model_key} skipped: model or embedding unavailable")
    
    # Load and predict with SVM models
    for model_key, model_path in {k: v for k, v in model_paths.items() if 'svm' in k}.items():
        emb_key = model_to_embedding[model_key]
        if os.path.exists(model_path) and precomputed_embeddings.get(emb_key) is not None:
            try:
                svm_service = SVMService(model_dir=models_dir)
                if svm_service.load_model(model_path):
                    eid, name, conf = svm_service.predict(precomputed_embeddings[emb_key], threshold=0.5)
                    results[model_key] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
                    logging.info(f"{model_key.upper()} prediction: {name or 'No match'} (conf: {conf:.4f})")
                else:
                    results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
                    logging.warning(f"Failed to load {model_key} model")
            except Exception as e:
                logging.error(f"{model_key} prediction error: {e}")
                results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
        else:
            results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
            logging.warning(f"{model_key} skipped: model or embedding unavailable")
    
    all_predictions = results
    logging.info("All predictions completed")
    return results

def main():
    global state, photos_taken, model, embedding_method, distance_metric, employee_id, employee_name, confidence, recognition_status, embeddings_extracted, all_predictions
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
        elif state == "recognizing":
            # Display all predictions
            y_offset = 30
            for model_key, pred in all_predictions.items():
                if pred['employee_id']:
                    text = f"{model_key}: {pred['employee_name']} ({pred['confidence']:.2f})"
                    color = (0, 255, 0)  # Green for match
                else:
                    text = f"{model_key}: No match ({pred['confidence']:.2f})"
                    color = (0, 0, 255)  # Red for no match
                cv2.putText(frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                y_offset += 20
            
            cv2.putText(frame, "Press 'R' to test another model", 
                        (10, frame.shape[0]-60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(frame, "Press 'T' to recapture, 'q' to exit", 
                        (10, frame.shape[0]-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        # Draw bounding boxes
        if faces is not None and len(faces) > 0:
            for face in faces:
                x, y, w, h = face[:4].astype(int)
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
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
            all_predictions.clear()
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
                        # Perform all predictions with loaded embeddings and models
                        all_predictions = perform_all_predictions()
                        state = "recognizing"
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
        
        elif state == "recognizing":
            if key == ord('r') or key == ord('R'):
                state = "waiting"
                all_predictions.clear()
                embeddings_extracted = False
                logging.info("Returned to waiting state to recapture!")
                # Delete directory to capture new photos
                if os.path.exists(crop_dir):
                    shutil.rmtree(crop_dir)
                os.makedirs(crop_dir, exist_ok=True)
            elif key == ord('t') or key == ord('T'):
                state = "waiting"
                all_predictions.clear()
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