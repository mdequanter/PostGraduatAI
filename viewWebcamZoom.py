import cv2
import subprocess
import sys
from ultralytics import YOLO

YOUTUBE_URL = "https://www.youtube.com/watch?v=Cp4RRAEgpeU"
MODEL_PATH = "yolov8n.pt"

zoom_center = None
zoom_factor = 2


def mouse_callback(event, x, y, flags, param):
    global zoom_center
    if event == cv2.EVENT_LBUTTONDOWN:
        zoom_center = (x, y)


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


def zoom_frame(frame):
    global zoom_center

    if zoom_center is None:
        return frame

    h, w = frame.shape[:2]
    zx, zy = zoom_center

    crop_w = w // zoom_factor
    crop_h = h // zoom_factor

    x1 = max(zx - crop_w // 2, 0)
    y1 = max(zy - crop_h // 2, 0)
    x2 = min(x1 + crop_w, w)
    y2 = min(y1 + crop_h, h)

    cropped = frame[y1:y2, x1:x2]
    zoomed = cv2.resize(cropped, (w, h))

    return zoomed


def main():
    global zoom_center

    try:
        print("Laad YOLO-model...")
        model = YOLO(MODEL_PATH)

        print("Directe stream-URL ophalen...")
        stream_url = get_stream_url(YOUTUBE_URL)
        print("Stream gevonden.")

        cap = cv2.VideoCapture(stream_url)
        if not cap.isOpened():
            raise RuntimeError("Kon de stream niet openen.")

        window = "YouTube Live + YOLO Detectie"
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, mouse_callback)

        print("Klik om in te zoomen.")
        print("Druk op 'r' om zoom te resetten.")
        print("Druk op 'q' om af te sluiten.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Geen frame ontvangen. Stream is mogelijk beëindigd.")
                break

            frame = zoom_frame(frame)

            # YOLO detectie
            results = model(frame, verbose=False)
            annotated_frame = results[0].plot()

            cv2.imshow(window, annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                zoom_center = None

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Fout: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()