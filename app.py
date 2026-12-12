from flask import Flask, render_template, Response, jsonify
import cv2
from deepface import DeepFace

app = Flask(__name__)

camera = cv2.VideoCapture(0)

current_emotion = "Waiting..."
current_recommendation = "Start the camera"


def generate_frames():
    global current_emotion, current_recommendation

    frame_count = 0
    last_emotion = "Waiting..."
    last_recommendation = "Start the camera"

    while True:
        success, frame = camera.read()

        if not success:
            break

        frame_count += 1

        # Analyze every 10th frame
        if frame_count % 10 == 0:
            try:
                result = DeepFace.analyze(
                    frame,
                    actions=["emotion"],
                    enforce_detection=False,
                    silent=True
                )

                if isinstance(result, list):
                    result = result[0]

                emotion = result.get("dominant_emotion", "unknown")

                if emotion == "happy":
                    recommendation = "You can attend the lecture"

                elif emotion == "neutral":
                    recommendation = "Consider your current mood"

                elif emotion == "sad":
                    recommendation = "Consider taking a break"

                else:
                    recommendation = "Expression detected"

                last_emotion = emotion.upper()
                last_recommendation = recommendation

                current_emotion = last_emotion
                current_recommendation = last_recommendation

            except Exception:
                pass

        # Display emotion on video
        cv2.putText(
            frame,
            "Emotion: " + last_emotion,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            last_recommendation,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Convert frame to JPEG
        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame +
            b"\r\n"
        )


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/status")
def status():
    return jsonify({
        "emotion": current_emotion,
        "recommendation": current_recommendation
    })


if __name__ == "__main__":
    app.run(
        debug=False,
        use_reloader=False
    )