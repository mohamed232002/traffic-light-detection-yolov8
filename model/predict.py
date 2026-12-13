
from ultralytics import YOLO
from pathlib import Path
import cv2

MODEL_PATH = Path(__file__).parent / "best.pt"

model = YOLO(str(MODEL_PATH))


def predict_image(image_path, conf=0.25):
    results = model.predict(
        source=image_path,
        conf=conf,
        save=False,
        verbose=False
    )
    return results[0]


def predict_video(video_path, output_path, conf=0.25):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 25

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create the output video.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            results = model.predict(
                source=frame,
                conf=conf,
                verbose=False
            )

            annotated_frame = results[0].plot()
            writer.write(annotated_frame)

    finally:
        cap.release()
        writer.release()

    return output_path
