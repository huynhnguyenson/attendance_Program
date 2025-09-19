import argparse
import psycopg2
import numpy as np

from sklearn.neighbors import KNeighborsClassifier
import joblib
import os
import sys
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
        print(f"Error checking column {column_name}: {e}")
        return False

def train_knn_for_column(embedding_column, n_neighbors, output_file):
    """
    Train a KNN model for a specific embedding column and save it to a file.
    
    Args:
        embedding_column (str): Database column for embeddings (e.g., 'sface_encoding').
        n_neighbors (int): Number of neighbors for KNN.
        output_file (str): Path to save the trained model (.pkl).
    
    Returns:
        bool: True if training succeeded, False otherwise.
    """
    print(f"\nTraining KNN for {embedding_column}, n_neighbors={n_neighbors}, output={output_file}")
    
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                # Check if column exists
                if not check_column_exists(cursor, embedding_column):
                    print(f"Column {embedding_column} does not exist in employees table. Skipping.")
                    return False
                
                # Query employees with valid embeddings
                query = f"SELECT id, name, {embedding_column} FROM employees WHERE {embedding_column} IS NOT NULL"
                cursor.execute(query)
                results = cursor.fetchall()
                
                if not results:
                    print(f"No employees found with valid {embedding_column}. Skipping.")
                    return False
                
                # Extract IDs, names, and embeddings
                employee_ids = []
                employee_names = []
                embeddings = []
                for row in results:
                    employee_id, name, encoding_bytes = row
                    try:
                        embedding = np.frombuffer(encoding_bytes, dtype=np.float32)
                        if embedding.size == 0:
                            print(f"Invalid {embedding_column} for employee ID={employee_id}, name={name}")
                            continue
                        employee_ids.append(employee_id)
                        employee_names.append(name)
                        embeddings.append(embedding)
                    except Exception as e:
                        print(f"Error processing {embedding_column} for employee ID={employee_id}: {e}")
                        continue
                
                if not embeddings:
                    print(f"No valid embeddings extracted from {embedding_column}. Skipping.")
                    return False
                
                print(f"Loaded {len(embeddings)} valid embeddings from {embedding_column}")
                print(f"Embedding dimension: {embeddings[0].shape}")
                
                # Train KNN model
                knn = KNeighborsClassifier(n_neighbors=n_neighbors, metric='euclidean')
                knn.fit(embeddings, employee_ids)
                
                # Save model and metadata
                model_data = {
                    'knn_model': knn,
                    'employee_ids': employee_ids,
                    'employee_names': {str(eid): name for eid, name in zip(employee_ids, employee_names)},
                    'embedding_column': embedding_column
                }
                
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                joblib.dump(model_data, output_file)
                print(f"Saved KNN model to {output_file}")
                print(f"KNN model details: n_neighbors={n_neighbors}, n_samples={len(employee_ids)}")
                return True
                
    except Exception as e:
        print(f"Error during KNN training for {embedding_column}: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Train KNN models for face recognition on multiple embedding columns")
    parser.add_argument('--n-neighbors', type=int, default=5, help='Number of neighbors for KNN')
    parser.add_argument('--output-dir', type=str, default='src/models', help='Output directory for trained models')
    
    args = parser.parse_args()
    
    # List of columns to train on
    embedding_columns = ['sface_encoding', 'ml_encoding', 'pca_encoding']
    success_count = 0
    
    print(f"Starting KNN training for {len(embedding_columns)} columns with n_neighbors={args.n_neighbors}")
    
    for column in embedding_columns:
        output_file = os.path.join(args.output_dir, f"knn_{column.replace('_encoding', '')}_model.pkl")
        success = train_knn_for_column(column, args.n_neighbors, output_file)
        if success:
            success_count += 1
    
    if success_count > 0:
        print(f"\nCompleted KNN training: {success_count}/{len(embedding_columns)} models trained successfully!")
    else:
        print("\nNo KNN models were trained successfully!")

if __name__ == "__main__":
    main()