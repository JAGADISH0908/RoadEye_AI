from flask import (
    Flask, send_from_directory, request, jsonify,
    session, redirect, url_for, send_file
)
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash
from urllib.parse import urlparse
from functools import wraps
from datetime import datetime
import cv2
import base64
import numpy as np
import sqlite3
import json
import os
import uuid
import secrets
import hmac
import threading

app = Flask(__name__)

# Session configuration
app.secret_key = (
    os.environ.get("ROADEYE_SECRET_KEY")
    or secrets.token_hex(32)
)

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# --------------------------------------------------
# YOLO MODEL - LAZY LOADING
# --------------------------------------------------

model = None
model_lock = threading.Lock()

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights",
    "best.pt"
)


def get_model():
    global model

    if model is None:
        with model_lock:
            if model is None:
                model = YOLO(MODEL_PATH)

    return model


# --------------------------------------------------
# DATABASE AND UPLOAD CONFIGURATION
# --------------------------------------------------

DATABASE = "roadeye.db"
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def init_db():
    """Create the complaints table if it does not exist."""

    with sqlite3.connect(DATABASE) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_id TEXT UNIQUE NOT NULL,
                address TEXT NOT NULL,
                location_link TEXT,
                image_path TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                detections TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


init_db()


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(".", "index.html")


# --------------------------------------------------
# YOLO POTHOLE DETECTION
# --------------------------------------------------

@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not file.mimetype or not file.mimetype.startswith("image/"):
        return jsonify({"error": "Please upload an image"}), 400

    try:
        image_bytes = np.frombuffer(
            file.read(),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            return jsonify({"error": "Invalid image file"}), 400

        # Load YOLO model only when detection is requested
        current_model = get_model()

        # Run prediction using CPU and reduced image size
        results = current_model.predict(
            source=image,
            conf=0.25,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        result = results[0]
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                coordinates = box.xyxy[0].cpu().tolist()
                confidence = float(box.conf[0].cpu())
                class_id = int(box.cls[0].cpu())

                detections.append({
                    "class_id": class_id,
                    "class_name": current_model.names[class_id],
                    "confidence": round(confidence, 4),
                    "box": [
                        round(value, 2)
                        for value in coordinates
                    ]
                })

        # Create annotated image
        annotated_image = result.plot()

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            raise ValueError("Could not create annotated image")

        annotated_base64 = base64.b64encode(
            buffer
        ).decode("utf-8")

        return jsonify({
            "success": True,
            "message": "YOLO analysis completed!",
            "count": len(detections),
            "image_width": int(image.shape[1]),
            "image_height": int(image.shape[0]),
            "detections": detections,
            "annotated_image": (
                "data:image/jpeg;base64," + annotated_base64
            )
        })

    except Exception:
        app.logger.exception("YOLO detection failed")

        return jsonify({
            "error": "Pothole detection failed. Please try again."
        }), 500


# --------------------------------------------------
# SUBMIT COMPLAINT
# --------------------------------------------------

@app.route("/submit-complaint", methods=["POST"])
def submit_complaint():
    """Save a pothole report, address and image."""

    if "image" not in request.files:
        return jsonify({
            "error": "Please include the road image"
        }), 400

    image_file = request.files["image"]

    address = request.form.get(
        "address", ""
    ).strip()

    location_link = request.form.get(
        "location_link", ""
    ).strip()

    if not address:
        return jsonify({
            "error": "Please enter the pothole location"
        }), 400

    if image_file.filename == "":
        return jsonify({
            "error": "No image selected"
        }), 400

    if not image_file.mimetype or not image_file.mimetype.startswith("image/"):
        return jsonify({
            "error": "Please upload an image file"
        }), 400

    if location_link:
        parsed = urlparse(location_link)

        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return jsonify({
                "error": "Please enter a valid Google Maps URL"
            }), 400

    try:
        pothole_count = int(
            request.form.get("pothole_count", "0")
        )

        detections = json.loads(
            request.form.get("detections", "[]")
        )

        if pothole_count < 0 or not isinstance(detections, list):
            raise ValueError("Invalid detection details")

    except (ValueError, json.JSONDecodeError):
        return jsonify({
            "error": "Invalid detection details"
        }), 400

    extension = os.path.splitext(
        secure_filename(image_file.filename)
    )[1].lower()

    if extension not in (".jpg", ".jpeg", ".png", ".webp"):
        return jsonify({
            "error": "Only JPG, PNG and WEBP images are accepted"
        }), 400

    complaint_id = "RE-" + uuid.uuid4().hex[:8].upper()

    saved_filename = complaint_id + extension

    image_path = os.path.join(
        UPLOAD_FOLDER,
        saved_filename
    )

    try:
        image_file.save(image_path)

        with sqlite3.connect(DATABASE) as connection:

            connection.execute("""
                INSERT INTO complaints
                (
                    complaint_id,
                    address,
                    location_link,
                    image_path,
                    pothole_count,
                    detections,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                complaint_id,
                address,
                location_link,
                image_path,
                pothole_count,
                json.dumps(detections),
                "Pending",
                datetime.now().isoformat(timespec="seconds")
            ))

            connection.commit()

        return jsonify({
            "success": True,
            "message": "Complaint saved successfully",
            "complaint_id": complaint_id
        }), 201

    except Exception:
        app.logger.exception("Could not save complaint")

        if os.path.exists(image_path):
            os.remove(image_path)

        return jsonify({
            "error": "Could not save complaint. Please try again."
        }), 500


# --------------------------------------------------
# TRACK COMPLAINT
# --------------------------------------------------

@app.route("/track-complaint", methods=["GET"])
def track_complaint():

    complaint_id = request.args.get(
        "complaint_id", ""
    ).strip().upper()

    if not complaint_id:
        return jsonify({
            "error": "Please enter your complaint ID"
        }), 400

    try:
        with sqlite3.connect(DATABASE) as connection:

            connection.row_factory = sqlite3.Row

            complaint = connection.execute("""
                SELECT
                    complaint_id,
                    address,
                    location_link,
                    pothole_count,
                    status,
                    created_at
                FROM complaints
                WHERE UPPER(complaint_id) = ?
            """, (complaint_id,)).fetchone()

        if complaint is None:
            return jsonify({
                "error": "No complaint found with that ID. Please check the ID and try again."
            }), 404

        return jsonify({
            "success": True,
            "complaint": {
                "complaint_id": complaint["complaint_id"],
                "address": complaint["address"],
                "location_link": complaint["location_link"],
                "pothole_count": complaint["pothole_count"],
                "status": complaint["status"],
                "created_at": complaint["created_at"]
            }
        }), 200

    except Exception:
        app.logger.exception("Could not retrieve complaint")

        return jsonify({
            "error": "Could not check the complaint right now. Please try again."
        }), 500


# --------------------------------------------------
# ADMIN AUTHENTICATION
# --------------------------------------------------

def admin_required(view_function):

    @wraps(view_function)
    def wrapped(*args, **kwargs):

        if not session.get("roadeye_admin"):

            if request.path.startswith("/admin/") and request.path != "/admin/login":
                return jsonify({
                    "error": "Please log in as administrator."
                }), 401

            return redirect(url_for("admin_login_page"))

        return view_function(*args, **kwargs)

    return wrapped


# --------------------------------------------------
# ADMIN PAGE
# --------------------------------------------------

@app.route("/admin")
def admin_login_page():
    return send_from_directory(".", "admin.html")


# --------------------------------------------------
# ADMIN LOGIN
# --------------------------------------------------

@app.route("/admin/login", methods=["POST"])
def admin_login():

    username = os.environ.get(
        "ROADEYE_ADMIN_USERNAME", ""
    )

    password_hash = os.environ.get(
        "ROADEYE_ADMIN_PASSWORD_HASH", ""
    )

    if not username or not password_hash:
        return jsonify({
            "error": "Admin login is not configured. Please configure the admin credentials on the server."
        }), 503

    data = request.get_json(silent=True) or {}

    submitted_username = str(
        data.get("username", "")
    )

    submitted_password = str(
        data.get("password", "")
    )

    if (
        hmac.compare_digest(submitted_username, username)
        and check_password_hash(password_hash, submitted_password)
    ):

        session.clear()
        session["roadeye_admin"] = True
        session.permanent = True

        return jsonify({
            "success": True
        }), 200

    return jsonify({
        "error": "Incorrect username or password."
    }), 401


# --------------------------------------------------
# ADMIN DASHBOARD DATA
# --------------------------------------------------

@app.route("/admin/data", methods=["GET"])
@admin_required
def admin_data():

    with sqlite3.connect(DATABASE) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                complaint_id,
                address,
                location_link,
                pothole_count,
                status,
                created_at
            FROM complaints
            ORDER BY id DESC
        """).fetchall()

    complaints = [dict(row) for row in rows]

    counts = {
        "Pending": 0,
        "In Progress": 0,
        "Resolved": 0
    }

    for complaint in complaints:

        if complaint["status"] in counts:
            counts[complaint["status"]] += 1

        complaint["image_url"] = (
            "/admin/image/" + complaint["complaint_id"]
        )

    return jsonify({
        "success": True,
        "complaints": complaints,
        "counts": counts
    })


# --------------------------------------------------
# ADMIN COMPLAINT IMAGE
# --------------------------------------------------

@app.route("/admin/image/<complaint_id>", methods=["GET"])
@admin_required
def admin_complaint_image(complaint_id):

    with sqlite3.connect(DATABASE) as connection:

        row = connection.execute("""
            SELECT image_path
            FROM complaints
            WHERE UPPER(complaint_id) = ?
        """, (complaint_id.upper(),)).fetchone()

    if row is None:
        return jsonify({
            "error": "Complaint not found."
        }), 404

    image_path = os.path.abspath(row[0])
    upload_root = os.path.abspath(UPLOAD_FOLDER)

    if (
        os.path.commonpath([image_path, upload_root]) != upload_root
        or not os.path.isfile(image_path)
    ):
        return jsonify({
            "error": "Complaint image is unavailable."
        }), 404

    return send_file(image_path)


# --------------------------------------------------
# ADMIN UPDATE COMPLAINT STATUS
# --------------------------------------------------

@app.route("/admin/update-status", methods=["POST"])
@admin_required
def admin_update_status():

    data = request.get_json(silent=True) or {}

    complaint_id = str(
        data.get("complaint_id", "")
    ).strip().upper()

    status = str(
        data.get("status", "")
    ).strip()

    allowed_statuses = {
        "Pending",
        "In Progress",
        "Resolved"
    }

    if not complaint_id or status not in allowed_statuses:
        return jsonify({
            "error": "Invalid complaint ID or status."
        }), 400

    with sqlite3.connect(DATABASE) as connection:

        cursor = connection.execute("""
            UPDATE complaints
            SET status = ?
            WHERE UPPER(complaint_id) = ?
        """, (status, complaint_id))

        connection.commit()

    if cursor.rowcount == 0:
        return jsonify({
            "error": "Complaint not found."
        }), 404

    return jsonify({
        "success": True,
        "status": status
    })


# --------------------------------------------------
# ADMIN LOGOUT
# --------------------------------------------------

@app.route("/admin/logout", methods=["POST"])
@admin_required
def admin_logout():

    session.clear()

    return jsonify({
        "success": True
    })


# --------------------------------------------------
# RUN FLASK
# --------------------------------------------------

if __name__ == "__main__":
    app.run(debug=False)
