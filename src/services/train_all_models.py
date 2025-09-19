import logging
import os
import sys

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add src directory to sys.path (assuming file is in src/services)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from attendance_services.knn_service import KNNService
from attendance_services.svm_service import SVMService

def train_all_models(output_dir='src/models'):
    """
    Call KNNService and SVMService to train 6 models (3 KNN + 3 SVM)
    for 3 columns sface_encoding, ml_encoding, pca_encoding, and save to output_dir.

    Parameters:
    -----------
    output_dir : str
        Directory to save the models (default: 'src/models').

    Returns:
    --------
    dict
        Dictionary containing the training status of each model:
        {'knn_sface': bool, 'knn_ml': bool, 'knn_pca': bool, 'svm_sface': bool, 'svm_ml': bool, 'svm_pca': bool}
    """
    logging.info(f"Starting training of all models in directory: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # Dictionary to store training status
    training_status = {
        'knn_sface': False,
        'knn_ml': False,
        'knn_pca': False,
        'svm_sface': False,
        'svm_ml': False,
        'svm_pca': False
    }

    # Train KNN models (overwrites existing models)
    logging.info("=== Starting KNN models training ===")
    knn_service = KNNService()
    knn_success = knn_service.train_model(n_neighbors=5, output_dir=output_dir)
    if knn_success:
        logging.info("KNN models training successful!")
        training_status['knn_sface'] = True
        training_status['knn_ml'] = True
        training_status['knn_pca'] = True
    else:
        logging.warning("KNN models training failed!")

    # Train SVM models (overwrites existing models)
    logging.info("=== Starting SVM models training ===")
    svm_service = SVMService(model_dir=output_dir)
    svm_success = svm_service.train_model(kernel='rbf', C=1.0, output_dir=output_dir)
    if svm_success:
        logging.info("SVM models training successful!")
        training_status['svm_sface'] = True
        training_status['svm_ml'] = True
        training_status['svm_pca'] = True
    else:
        logging.warning("SVM models training failed!")

    logging.info(f"Completed training of all models. Results: {training_status}")
    return training_status

if __name__ == "__main__":
    train_all_models()