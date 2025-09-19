import os
import sys
import cv2
import shutil
import logging
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add src directory to sys.path (assuming file is in src/)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from face_detection.yunet_face_detector import YuNetFaceDetector
from services.database import init_db
from services.insert_database import insert_employee_encoding
from services.train_all_models import train_all_models

# Initialize global variables
detector = YuNetFaceDetector()
state = "waiting"  # waiting, capturing, showing_result
photos_taken = 0
crop_dir = "crop_employees"

def capture_faces(name, crop_dir="crop_employees", num_photos=30, camera_url=0):
    """
    Open camera, capture faces, save cropped images to crop_dir.
    Returns (success, [list_of_image_paths]).
    """
    global photos_taken, state
    # Clear crop_dir before capturing
    if os.path.exists(crop_dir):
        shutil.rmtree(crop_dir)
    os.makedirs(crop_dir)
    logging.info(f"Created crop directory: {crop_dir}")

    cap = cv2.VideoCapture(camera_url)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        logging.error("Failed to connect to camera!")
        return False, []

    photo_paths = []
    capture_mode = False

    while True:
        ret, frame = cap.read()
        if not ret:
            logging.error("Failed to read frame from camera!")
            break

        frame = cv2.flip(frame, 1)
        detector.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = detector.detector.detect(frame)

        # Draw bounding boxes for visual feedback
        if faces is not None:
            for face in faces:
                x, y, w, h = face[:4].astype(int)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Display state-specific messages
        if state == "waiting":
            cv2.putText(frame, f"Prepare to capture for {name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'T' to start, 'q' to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        elif state == "capturing":
            cv2.putText(frame, f"Capturing for {name}: {photos_taken}/{num_photos}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Capture Faces", frame)
        key = cv2.waitKey(10) & 0xFF  # 10ms delay for smooth updates

        if key == ord("q"):
            logging.info("Exiting capture process!")
            break
        elif key == ord("t") and state == "waiting":
            capture_mode = True
            state = "capturing"
            logging.info(f"Started capturing photos for {name}")

        if capture_mode and state == "capturing" and faces is not None and len(faces) > 0:
            photos_taken += 1
            face_img, face_path = detector.detect_and_crop(
                frame, target_size=(112, 112), crop_dir=crop_dir,
                name=name, photo_idx=photos_taken
            )
            if face_img is None or face_path is None:
                logging.warning(f"Failed to crop face for photo {photos_taken}")
                photos_taken -= 1
                continue

            # Validate saved image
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
                photo_paths.append(face_path)
                logging.info(f"Saved photo {photos_taken}/{num_photos}: {face_path}")

            if photos_taken >= num_photos:
                logging.info(f"Captured {len(photo_paths)} photos successfully!")
                break

    cap.release()
    cv2.destroyAllWindows()
    success = len(photo_paths) >= num_photos
    return success, photo_paths

def main():
    global state, photos_taken
    logging.info("Starting registration program...")
    try:
        init_db()
        logging.info("Database initialized successfully")
    except Exception as e:
        logging.error(f"Failed to initialize database: {e}")
        return

    while True:
        name = input("Enter employee name (e.g., John Doe): ").strip()
        if not name:
            print("Name cannot be empty!")
            logging.warning("Empty name input received")
            continue

        state = "waiting"
        photos_taken = 0
        success, photo_paths = capture_faces(name, crop_dir=crop_dir)

        if not success or not photo_paths:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not cap.isOpened():
                logging.error("Failed to connect to camera for error display!")
                return

            while True:
                ret, frame = cap.read()
                if not ret:
                    logging.error("Failed to read frame from camera!")
                    break
                frame = cv2.flip(frame, 1)
                detector.detector.setInputSize((frame.shape[1], frame.shape[0]))
                _, faces = detector.detector.detect(frame)
                if faces is not None:
                    for face in faces:
                        x, y, w, h = face[:4].astype(int)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                cv2.putText(frame, f"Capture for {name} failed!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "Press 'r' to retry, 'q' to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.imshow("Capture Faces", frame)
                key = cv2.waitKey(10) & 0xFF

                if key == ord("q"):
                    logging.info("Exiting program due to capture failure")
                    cap.release()
                    cv2.destroyAllWindows()
                    break
                elif key == ord("r"):
                    logging.info("Retrying capture for new employee")
                    break
            cap.release()
            cv2.destroyAllWindows()
            continue

        # Call insert module to compute embeddings, insert to DB, and clean up crop_dir
        logging.info(f"Inserting employee {name} into database...")
        insert_success = insert_employee_encoding(name, crop_dir)

        # Train all models if insertion is successful
        training_status = {'knn_sface': False, 'knn_ml': False, 'knn_pca': False,
                          'svm_sface': False, 'svm_ml': False, 'svm_pca': False}
        if insert_success:
            logging.info("Starting model training after successful insertion...")
            training_status = train_all_models(output_dir='src/models')
            logging.info(f"Training completed: {training_status}")

        # Display insertion and training results
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            logging.error("Failed to connect to camera for result display!")
            return

        state = "showing_result"
        while True:
            ret, frame = cap.read()
            if not ret:
                logging.error("Failed to read frame from camera!")
                break
            frame = cv2.flip(frame, 1)
            detector.detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, faces = detector.detector.detect(frame)
            if faces is not None:
                for face in faces:
                    x, y, w, h = face[:4].astype(int)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            status_color = (0, 255, 0) if insert_success else (0, 0, 255)
            status_text = "Success!" if insert_success else "Failed!"
            cv2.putText(frame, f"Registration for {name}: {status_text}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

            # Display training results
            y_offset = 60
            for model, status in training_status.items():
                status_text = "Success" if status else "Failed"
                status_color = (0, 255, 0) if status else (0, 0, 255)
                cv2.putText(frame, f"{model.upper()}: {status_text}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                y_offset += 30

            cv2.putText(frame, "Press 'r' to add new employee, 'q' to quit", (10, frame.shape[0] - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("Capture Faces", frame)
            key = cv2.waitKey(10) & 0xFF

            if key == ord("q"):
                logging.info("Exiting program!")
                cap.release()
                cv2.destroyAllWindows()
                break
            elif key == ord("r"):
                logging.info("Starting new employee registration")
                state = "waiting"
                break

        cap.release()
        cv2.destroyAllWindows()
        
        if key == ord("q"):
            break

    # Final model training to ensure all models are up-to-date
    logging.info("Performing final model training before exit...")
    final_training_status = train_all_models(output_dir='src/models')
    logging.info(f"Final training completed: {final_training_status}")

if __name__ == "__main__":
    main()