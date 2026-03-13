import cv2
import subprocess
import sys
from ultralytics import YOLO

#YOUTUBE_URL = "https://www.youtube.com/live/8JCk5M_xrBs?si=mznENs30Y_VPM2V6"
YOUTUBE_URL = "https://www.youtube.com/watch?v=Cp4RRAEgpeU"
MODEL_PATH = "yolov8n.pt"   # of jouw eigen model, bv. best.pt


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
        print("Laad YOLO-model...")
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

            # YOLO detectie uitvoeren
            results = model(frame, verbose=False)

            # Bounding boxes tekenen
            annotated_frame = results[0].plot()

            cv2.imshow("YouTube Live + YOLO Detectie", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Fout: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()