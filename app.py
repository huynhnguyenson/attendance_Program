from flask import Flask, jsonify, request
from services.attendance import log_attendance
from services.database import get_db_connection
from services.sign_up import capture_faces, add_employee_to_db

app = Flask(__name__)

@app.route("/")
def index():
    return jsonify({"message": "Attendance system is running!"})

@app.route("/attendance", methods=["POST"])
def attendance():
    data = request.json
    employee_id = data.get("employee_id")
    employee_name = data.get("employee_name")
    log_attendance(employee_id, employee_name)
    return jsonify({"status": "success", "employee": employee_name})

@app.route("/db-check")
def db_check():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT NOW()")
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    return {"db_time": str(result[0])}

@app.route("/sign-up", methods=["POST"])
def sign_up():
    """
    Gọi API để mở camera, chụp mặt và thêm vào DB
    """
    data = request.json
    name = data.get("name")

    success, photos = capture_faces(name)
    if not success:
        return jsonify({"error": "Không thể chụp đủ ảnh"}), 400

    try:
        employee_id = add_employee_to_db(name, photos)
        return jsonify({"status": "success", "employee_id": employee_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)