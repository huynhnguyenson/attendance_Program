import argparse
import psycopg2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import joblib
import os
import sys
import time
import base64
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.services.database import get_db_connection

def check_column_exists(cursor, column_name):
    """
    Check if a column exists in the employees table.
    """
    try:
        cursor.execute("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_name = 'employees' AND column_name = %s
        """, (column_name,))
        return bool(cursor.fetchone())
    except Exception as e:
        logging.error(f"Error checking column {column_name}: {e}")
        return False

def train_svm_for_column(embedding_column, kernel='rbf', C=1.0, output_file=None):
    """
    Train an SVM model for a specific embedding column and save it to a file.
    
    Args:
        embedding_column (str): Database column for embeddings (e.g., 'sface_encoding').
        kernel (str): Kernel type for SVM (default: 'rbf').
        C (float): Regularization parameter for SVM (default: 1.0).
        output_file (str): Path to save the trained model (.pkl).
    
    Returns:
        bool: True if training succeeded, False otherwise.
    """
    logging.info(f"Training SVM for {embedding_column}, kernel={kernel}, C={C}, output={output_file}")
    start_time = time.time()
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                # Check if column exists
                if not check_column_exists(cursor, embedding_column):
                    logging.error(f"Column {embedding_column} does not exist in employees table. Skipping.")
                    return False
                
                # Query employees with valid embeddings
                query = f"SELECT id, name, {embedding_column} FROM employees WHERE {embedding_column} IS NOT NULL"
                cursor.execute(query)
                results = cursor.fetchall()
                
                if not results:
                    logging.error(f"No employees found with valid {embedding_column}. Skipping.")
                    return False
                
                # Extract IDs, names, and embeddings
                employee_ids = []
                employee_names = []
                embeddings = []
                for row in results:
                    employee_id, name, encoding_bytes = row
                    try:
                        # Try to decode as binary (BYTEA)
                        embedding = np.frombuffer(encoding_bytes, dtype=np.float32)
                        if embedding.size == 0 or np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                            logging.warning(f"Invalid {embedding_column} for employee ID={employee_id}, name={name}")
                            continue
                        employee_ids.append(employee_id)
                        employee_names.append(name)
                        embeddings.append(embedding)
                    except Exception as e:
                        # Try decoding as base64
                        logging.info(f"Binary decode failed for employee ID={employee_id}, trying base64...")
                        try:
                            binary_data = base64.b64decode(encoding_bytes)
                            embedding = np.frombuffer(binary_data, dtype=np.float32)
                            if embedding.size == 0 or np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
                                logging.warning(f"Invalid base64 {embedding_column} for employee ID={employee_id}, name={name}")
                                continue
                            employee_ids.append(employee_id)
                            employee_names.append(name)
                            embeddings.append(embedding)
                        except Exception as e2:
                            logging.error(f"Error processing {embedding_column} for employee ID={employee_id}: {e2}")
                            continue
                
                if not embeddings:
                    logging.error(f"No valid embeddings extracted from {embedding_column}. Skipping.")
                    return False
                
                logging.info(f"Loaded {len(embeddings)} valid embeddings from {embedding_column}")
                logging.info(f"Embedding dimension: {embeddings[0].shape}")
                
                # Check number of classes
                unique_labels = len(set(employee_ids))
                if unique_labels < 2:
                    logging.error(f"Need at least 2 classes for SVM training, got {unique_labels} class. Skipping.")
                    return False
                
                # Check feature vector consistency
                feature_lengths = [len(f) for f in embeddings]
                if len(set(feature_lengths)) > 1:
                    logging.error(f"Inconsistent feature vector lengths: {feature_lengths}")
                    return False
                
                embeddings = np.array(embeddings)
                employee_ids = np.array(employee_ids)
                
                # Perform cross-validation if enough samples per class
                if len(embeddings) == unique_labels:
                    logging.info("Each class has only 1 sample, skipping cross-validation")
                else:
                    max_splits = min(5, min(np.bincount(employee_ids)))
                    if max_splits >= 2:
                        svm_model_temp = SVC(kernel=kernel, C=C, probability=True)
                        cv_scores = cross_val_score(svm_model_temp, embeddings, employee_ids, cv=max_splits, scoring='accuracy')
                        logging.info(f"Cross-validation ({max_splits}-fold) accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
                    else:
                        logging.info("Too few samples per class, skipping cross-validation")
                
                # Train SVM model
                svm_model = SVC(kernel=kernel, C=C, probability=True)
                svm_model.fit(embeddings, employee_ids)
                logging.info("Trained SVM model successfully")
                
                # Save model and metadata
                model_data = {
                    'svm_model': svm_model,
                    'employee_ids': employee_ids,
                    'employee_names': {str(eid): name for eid, name in zip(employee_ids, employee_names)},
                    'embedding_column': embedding_column,
                    'feature_count': embeddings.shape[1]
                }
                
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                joblib.dump(model_data, output_file)
                logging.info(f"Saved SVM model to {output_file}")
                logging.info(f"SVM model details: kernel={kernel}, C={C}, n_samples={len(employee_ids)}")
                logging.info(f"Training time: {time.time() - start_time:.2f} seconds")
                return True
                
    except Exception as e:
        logging.error(f"Error during SVM training for {embedding_column}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Train SVM models for face recognition on multiple embedding columns")
    parser.add_argument('--kernel', type=str, default='rbf', help='Kernel type for SVM (e.g., rbf, linear)')
    parser.add_argument('--C', type=float, default=1.0, help='Regularization parameter for SVM')
    parser.add_argument('--output-dir', type=str, default='src/models', help='Output directory for trained models')
    
    args = parser.parse_args()
    
    # List of columns to train on
    embedding_columns = ['sface_encoding', 'ml_encoding', 'pca_encoding']
    success_count = 0
    
    logging.info(f"Starting SVM training for {len(embedding_columns)} columns with kernel={args.kernel}, C={args.C}")
    
    for column in embedding_columns:
        output_file = os.path.join(args.output_dir, f"svm_{column.replace('_encoding', '')}_model.pkl")
        success = train_svm_for_column(column, args.kernel, args.C, output_file)
        if success:
            success_count += 1
    
    if success_count > 0:
        logging.info(f"Completed SVM training: {success_count}/{len(embedding_columns)} models trained successfully!")
    else:
        logging.error("No SVM models were trained successfully!")

if __name__ == "__main__":
    main()