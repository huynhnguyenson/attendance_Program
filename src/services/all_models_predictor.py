import os
import sys
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add src directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from attendance_services.sface_service import SFaceService
from attendance_services.knn_service import KNNService
from attendance_services.svm_service import SVMService

class AllModelsPredictor:
    """
    Service to load all 6 models (SFace, 3 KNN, 3 SVM) and 3 embeddings from npy files,
    then perform predictions for each valid combination.
    """
    
    def __init__(self, embeddings_dir='src/services/vector_database_bunker_for_test', models_dir='src/models'):
        """
        Initialize the predictor.
        
        Parameters:
        -----------
        embeddings_dir : str
            Directory containing the .npy embedding files (default: 'src/services/vector_database_bunker_for_test').
        models_dir : str
            Directory containing the .pkl model files (default: 'src/models').
        """
        self.embeddings_dir = embeddings_dir
        self.models_dir = models_dir
        self.embeddings = {}
        self.services = {}
        self.load_embeddings('attendance')  # Assume name='attendance' for npy files
        self.load_all_models()
    
    def load_embeddings(self, name='attendance'):
        """
        Load the 3 embedding .npy files.
        
        Parameters:
        -----------
        name : str
            Base name for the .npy files (default: 'attendance').
        
        Returns:
        --------
        bool
            True if all embeddings loaded successfully, False otherwise.
        """
        embedding_files = {
            'sface': os.path.join(self.embeddings_dir, f"{name}_avg_embedding_sface.npy"),
            'ml': os.path.join(self.embeddings_dir, f"{name}_avg_embedding_ml.npy"),
            'pca': os.path.join(self.embeddings_dir, f"{name}_avg_embedding_reduced_ml.npy")
        }
        
        for key, file_path in embedding_files.items():
            try:
                if os.path.exists(file_path):
                    embedding = np.load(file_path)
                    if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                        logging.warning(f"Embedding {key.upper()} contains invalid values (NaN or Inf): {file_path}")
                        self.embeddings[key] = None
                    else:
                        self.embeddings[key] = embedding
                        logging.info(f"Loaded {key.upper()} embedding from {file_path} (shape: {embedding.shape})")
                else:
                    logging.warning(f"Embedding file not found: {file_path}")
                    self.embeddings[key] = None
            except Exception as e:
                logging.error(f"Error loading {key.upper()} embedding: {e}")
                self.embeddings[key] = None
        
        success = all(self.embeddings.values() is not None)
        if success:
            logging.info("All embeddings loaded successfully")
        else:
            logging.warning("Some embeddings failed to load")
        return success
    
    def load_all_models(self):
        """
        Load all 6 models: SFace (from DB), 3 KNN, 3 SVM.
        """
        # Load SFaceService (loads from DB automatically)
        try:
            self.services['sface'] = SFaceService()
            if self.services['sface'].employee_ids:
                logging.info("SFaceService loaded successfully from DB")
            else:
                logging.warning("SFaceService loaded but no employee data found in DB")
        except Exception as e:
            logging.error(f"Error loading SFaceService: {e}")
            self.services['sface'] = None
        
        # Define model paths for KNN and SVM
        model_paths = {
            'knn_sface': os.path.join(self.models_dir, 'knn_sface_model.pkl'),
            'knn_ml': os.path.join(self.models_dir, 'knn_ml_model.pkl'),
            'knn_pca': os.path.join(self.models_dir, 'knn_reduced_ml_model.pkl'),  # or knn_pca_model.pkl
            'svm_sface': os.path.join(self.models_dir, 'svm_sface_model.pkl'),
            'svm_ml': os.path.join(self.models_dir, 'svm_ml_model.pkl'),
            'svm_pca': os.path.join(self.models_dir, 'svm_reduced_ml_model.pkl')   # or svm_pca_model.pkl
        }
        
        # Load KNN models
        for model_key, model_path in {k: v for k, v in model_paths.items() if 'knn' in k}.items():
            try:
                service = KNNService(model_path=model_path)
                if service.load_model(model_path):
                    self.services[model_key] = service
                    logging.info(f"{model_key.upper()} model loaded successfully")
                else:
                    logging.warning(f"Failed to load {model_key} model")
                    self.services[model_key] = None
            except Exception as e:
                logging.error(f"Error loading {model_key}: {e}")
                self.services[model_key] = None
        
        # Load SVM models
        for model_key, model_path in {k: v for k, v in model_paths.items() if 'svm' in k}.items():
            try:
                service = SVMService(model_dir=self.models_dir)
                if service.load_model(model_path):
                    self.services[model_key] = service
                    logging.info(f"{model_key.upper()} model loaded successfully")
                else:
                    logging.warning(f"Failed to load {model_key} model")
                    self.services[model_key] = None
            except Exception as e:
                logging.error(f"Error loading {model_key}: {e}")
                self.services[model_key] = None
    
    def predict_all(self, distance_metric='euclidean', sface_threshold=0.6, knn_threshold=0.3, svm_threshold=0.5):
        """
        Perform predictions using all loaded models and embeddings.
        
        Parameters:
        -----------
        distance_metric : str
            Distance metric for SFace (default: 'euclidean').
        sface_threshold : float
            Threshold for SFace confidence (default: 0.6).
        knn_threshold : float
            Threshold for KNN confidence (default: 0.3).
        svm_threshold : float
            Threshold for SVM confidence (default: 0.5).
        
        Returns:
        --------
        dict
            Dictionary of prediction results:
            {
                'sface': {'employee_id': int/None, 'employee_name': str/None, 'confidence': float},
                'knn_sface': {...},
                'knn_ml': {...},
                'knn_pca': {...},
                'svm_sface': {...},
                'svm_ml': {...},
                'svm_pca': {...}
            }
        """
        results = {}
        
        # SFace prediction (uses sface embedding)
        if self.services.get('sface') and self.embeddings.get('sface') is not None:
            try:
                eid, name, conf = self.services['sface'].predict(
                    self.embeddings['sface'], threshold=sface_threshold, distance_metric=distance_metric
                )
                results['sface'] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
                logging.info(f"SFace prediction: {name} (ID: {eid}, conf: {conf:.4f})")
            except Exception as e:
                logging.error(f"SFace prediction error: {e}")
                results['sface'] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
        else:
            results['sface'] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
            logging.warning("SFace prediction skipped: service or embedding unavailable")
        
        # KNN predictions
        knn_combinations = [
            ('knn_sface', 'sface'),
            ('knn_ml', 'ml'),
            ('knn_pca', 'pca')
        ]
        for model_key, emb_key in knn_combinations:
            if self.services.get(model_key) and self.embeddings.get(emb_key) is not None:
                try:
                    eid, name, conf = self.services[model_key].predict(self.embeddings[emb_key], threshold=knn_threshold)
                    results[model_key] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
                    logging.info(f"{model_key.upper()} prediction: {name} (ID: {eid}, conf: {conf:.4f})")
                except Exception as e:
                    logging.error(f"{model_key} prediction error: {e}")
                    results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
            else:
                results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
                logging.warning(f"{model_key} prediction skipped: service or embedding unavailable")
        
        # SVM predictions
        svm_combinations = [
            ('svm_sface', 'sface'),
            ('svm_ml', 'ml'),
            ('svm_pca', 'pca')
        ]
        for model_key, emb_key in svm_combinations:
            if self.services.get(model_key) and self.embeddings.get(emb_key) is not None:
                try:
                    eid, name, conf = self.services[model_key].predict(self.embeddings[emb_key], threshold=svm_threshold)
                    results[model_key] = {'employee_id': eid, 'employee_name': name, 'confidence': conf}
                    logging.info(f"{model_key.upper()} prediction: {name} (ID: {eid}, conf: {conf:.4f})")
                except Exception as e:
                    logging.error(f"{model_key} prediction error: {e}")
                    results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
            else:
                results[model_key] = {'employee_id': None, 'employee_name': None, 'confidence': 0.0}
                logging.warning(f"{model_key} prediction skipped: service or embedding unavailable")
        
        logging.info("All predictions completed")
        return results

if __name__ == "__main__":
    # Example usage
    predictor = AllModelsPredictor()
    results = predictor.predict_all()
    print("Prediction Results:")
    for model, pred in results.items():
        status = "MATCH" if pred['employee_id'] else "NO MATCH"
        print(f"{model.upper()}: {pred['employee_name']} (ID: {pred['employee_id']}, Conf: {pred['confidence']:.4f}) - {status}")