from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import base64

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process_image():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    operation = request.form.get("operation", "grayscale")

    # Read uploaded image
    image_bytes = image_file.read()
    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Could not read image"}), 400

    detection_message = "Image processed successfully."

    # Grayscale
    if operation == "grayscale":
        result = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Edge Detection
    elif operation == "edges":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        result = cv2.Canny(gray, 100, 200)

        # Face Detection
    elif operation == "face":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )

        if face_cascade.empty():
            return jsonify({
                "error": "Face detection model could not be loaded."
            }), 500

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        result = image.copy()

        for (x, y, w, h) in faces:
            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

        if len(faces) == 0:
            detection_message = "No face detected. Try a clear photograph."
        else:
            detection_message = f"{len(faces)} face(s) detected."

    else:
        return jsonify({"error": "Unknown operation"}), 400

    # Convert result to PNG
    success, buffer = cv2.imencode(".png", result)

    if not success:
        return jsonify({"error": "Could not process image"}), 500

    # Convert image to Base64
    encoded_image = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "image": "data:image/png;base64," + encoded_image,
        "message": detection_message
    })


if __name__ == "__main__":
    app.run(debug=True)
