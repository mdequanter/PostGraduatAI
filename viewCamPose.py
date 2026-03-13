import cv2
import subprocess
import sys
from ultralytics import YOLO

# YOUTUBE_URL = "https://www.youtube.com/live/8JCk5M_xrBs?si=mznENs30Y_VPM2V6"
YOUTUBE_URL = "https://www.youtube.com/watch?v=Cp4RRAEgpeU"

# Gebruik een pose-model
MODEL_PATH = "yolov8n-pose.pt"


def get_stream_url(youtube_url: str) -> str:
    cmd = ["yt-dlp", "-g", youtube_url]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp fout:\n{result.stderr}")

    for line in result.stdout.splitlines():
        line = line.strip()
        if line.startswith("http"):
            return line

    raise RuntimeError("Geen geldige stream-URL gevonden.")


def main():
    try:
        print("Laad YOLO pose-model...")
        model = YOLO(MODEL_PATH)

        print("Directe stream-URL ophalen...")
        stream_url = get_stream_url(YOUTUBE_URL)
        print("Stream gevonden.")

        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            raise RuntimeError("Kon de stream niet openen.")

        print("Druk op 'q' om af te sluiten.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Geen frame ontvangen. Stream is mogelijk beëindigd.")
                break

            # Pose detection uitvoeren
            results = model(frame, verbose=False)

            # Teken skeletons + bounding boxes + keypoints
            annotated_frame = results[0].plot()

            # Optioneel: aantal gedetecteerde personen tonen
            person_count = 0
            if results[0].boxes is not None:
                person_count = len(results[0].boxes)

            cv2.putText(
                annotated_frame,
                f"Persons detected: {person_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("YouTube Stream + Pose Detection", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Fout: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()