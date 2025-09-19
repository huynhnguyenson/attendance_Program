import os
import logging
from typing import Optional
import psycopg2
from psycopg2 import pool
from dotenv import load_dotenv
from contextlib import contextmanager

# Thiết lập logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load biến môi trường từ file .env
load_dotenv()
# Lấy thông tin từ biến môi trường
DB_CONFIG = {
    'dbname': os.getenv('DB_NAME'),
    'user': os.getenv('DB_USER'),
    'password': os.getenv('DB_PASSWORD'),
    'host': os.getenv('DB_HOST'),
    'port': os.getenv('DB_PORT'),
    'sslmode': os.getenv('DB_SSLMODE'),
    'channel_binding': os.getenv('DB_CHANNEL_BINDING', 'prefer')
}

# Kiểm tra xem các biến môi trường có tồn tại
for key, value in DB_CONFIG.items():
    if value is None:
        logger.error(f"Biến môi trường {key} không được thiết lập!")
        raise ValueError(f"Biến môi trường {key} không được thiết lập!")

# Biến toàn cục cho connection pool
connection_pool: Optional[pool.SimpleConnectionPool] = None

def init_db() -> None:
    """
    Khởi tạo connection pool cho cơ sở dữ liệu PostgreSQL.
    Chỉ gọi một lần khi ứng dụng khởi động.
    """
    global connection_pool
    if connection_pool is None:
        try:
            connection_pool = psycopg2.pool.SimpleConnectionPool(
                minconn=1,
                maxconn=10,  # Có thể điều chỉnh tùy theo nhu cầu
                **DB_CONFIG
            )
            logger.info("✅ Đã tạo connection pool thành công")
        except Exception as e:
            logger.error(f"❌ Lỗi khi tạo connection pool: {e}")
            raise

@contextmanager
def get_db_connection():
    """
    Context manager để lấy và trả connection từ pool.
    Sử dụng trong khối with để đảm bảo connection được trả về pool.
    
    Ví dụ:
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT * FROM employees")
                results = cursor.fetchall()
    """
    if connection_pool is None:
        init_db()
    
    conn = None
    try:
        conn = connection_pool.getconn()
        logger.debug("Lấy connection từ pool")
        yield conn
    except Exception as e:
        logger.error(f"Lỗi khi lấy connection: {e}")
        raise
    finally:
        if conn:
            connection_pool.putconn(conn)
            logger.debug("Đã trả connection về pool")

def close_db_pool() -> None:
    """
    Đóng toàn bộ connection pool khi ứng dụng tắt.
    """
    global connection_pool
    if connection_pool:
        connection_pool.closeall()
        logger.info("🔒 Đã đóng tất cả connection trong pool")
        connection_pool = None