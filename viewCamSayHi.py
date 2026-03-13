import cv2
import subprocess
import sys
from ultralytics import YOLO

# YOUTUBE_URL = "https://www.youtube.com/live/8JCk5M_xrBs?si=mznENs30Y_VPM2V6"
YOUTUBE_URL = "https://www.youtube.com/watch?v=Cp4RRAEgpeU"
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


def is_valid_conf(conf, min_conf=0.25):
    return conf is not None and conf > min_conf


def arms_up(keypoints_xy, keypoints_conf):
    """
    Lossere detectie:
    - arm omhoog als pols ongeveer op schouderhoogte of hoger zit
    - elleboog mag iets lager zitten
    """

    LEFT_SHOULDER = 5
    RIGHT_SHOULDER = 6
    LEFT_ELBOW = 7
    RIGHT_ELBOW = 8
    LEFT_WRIST = 9
    RIGHT_WRIST = 10

    shoulder_margin = 35
    elbow_margin = 50

    left_arm_up = False
    right_arm_up = False

    # Linkerarm
    if (
        is_valid_conf(keypoints_conf[LEFT_SHOULDER])
        and is_valid_conf(keypoints_conf[LEFT_WRIST])
    ):
        _, l_sh_y = keypoints_xy[LEFT_SHOULDER]
        _, l_wr_y = keypoints_xy[LEFT_WRIST]

        if is_valid_conf(keypoints_conf[LEFT_ELBOW]):
            _, l_el_y = keypoints_xy[LEFT_ELBOW]
            left_elbow_ok = l_el_y < (l_sh_y + elbow_margin)
        else:
            left_elbow_ok = True

        if l_wr_y < (l_sh_y + shoulder_margin) and left_elbow_ok:
            left_arm_up = True

    # Rechterarm
    if (
        is_valid_conf(keypoints_conf[RIGHT_SHOULDER])
        and is_valid_conf(keypoints_conf[RIGHT_WRIST])
    ):
        _, r_sh_y = keypoints_xy[RIGHT_SHOULDER]
        _, r_wr_y = keypoints_xy[RIGHT_WRIST]

        if is_valid_conf(keypoints_conf[RIGHT_ELBOW]):
            _, r_el_y = keypoints_xy[RIGHT_ELBOW]
            right_elbow_ok = r_el_y < (r_sh_y + elbow_margin)
        else:
            right_elbow_ok = True

        if r_wr_y < (r_sh_y + shoulder_margin) and right_elbow_ok:
            right_arm_up = True

    return left_arm_up, right_arm_up


def get_body_center(keypoints_xy, keypoints_conf, box_xyxy):
    """
    Probeer een zinvol lichaamscentrum te vinden.
    Eerst schouders/heupen, anders bbox-centrum.
    """
    candidate_indices = [5, 6, 11, 12]  # shoulders + hips
    valid_points = []

    for idx in candidate_indices:
        if idx < len(keypoints_conf) and is_valid_conf(keypoints_conf[idx]):
            valid_points.append(keypoints_xy[idx])

    if valid_points:
        x = int(sum(p[0] for p in valid_points) / len(valid_points))
        y = int(sum(p[1] for p in valid_points) / len(valid_points))
        return x, y

    x1, y1, x2, y2 = box_xyxy
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def draw_pose_only(frame, keypoints_xy, keypoints_conf, color=(0, 255, 0)):
    """
    Teken enkel de pose-skeletlijnen en keypoints.
    """
    # COCO pose verbindingen
    skeleton = [
        (5, 6),    # shoulders
        (5, 7), (7, 9),    # left arm
        (6, 8), (8, 10),   # right arm
        (5, 11), (6, 12),  # torso
        (11, 12),          # hips
        (11, 13), (13, 15),  # left leg
        (12, 14), (14, 16)   # right leg
    ]

    # lijnen
    for a, b in skeleton:
        if a < len(keypoints_conf) and b < len(keypoints_conf):
            if is_valid_conf(keypoints_conf[a]) and is_valid_conf(keypoints_conf[b]):
                pt1 = tuple(map(int, keypoints_xy[a]))
                pt2 = tuple(map(int, keypoints_xy[b]))
                cv2.line(frame, pt1, pt2, color, 2)

    # punten
    for i in range(len(keypoints_xy)):
        if is_valid_conf(keypoints_conf[i]):
            x, y = map(int, keypoints_xy[i])
            cv2.circle(frame, (x, y), 4, color, -1)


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

            display_frame = frame.copy()

            # Lossere drempel
            results = model(frame, verbose=False, conf=0.20)

            hands_up_count = 0

            if (
                results[0].boxes is not None
                and results[0].keypoints is not None
                and len(results[0].boxes) > 0
            ):
                boxes = results[0].boxes
                keypoints_xy_all = results[0].keypoints.xy.cpu().numpy()
                keypoints_conf_all = results[0].keypoints.conf.cpu().numpy()

                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    keypoints_xy = keypoints_xy_all[i]
                    keypoints_conf = keypoints_conf_all[i]

                    left_arm_up, right_arm_up = arms_up(keypoints_xy, keypoints_conf)
                    
                    #person_hands_up = left_arm_up or right_arm_up
                    person_hands_up = left_arm_up and right_arm_up

                    if person_hands_up:
                        hands_up_count += 1

                        # Enkel pose tonen
                        draw_pose_only(display_frame, keypoints_xy, keypoints_conf, color=(0, 255, 0))

                        # Optioneel subtiele bbox + label
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                        label_parts = []
                        if left_arm_up:
                            label_parts.append("LEFT HAND UP")
                        if right_arm_up:
                            label_parts.append("RIGHT HAND UP")

                        label = " | ".join(label_parts)
                        cv2.putText(
                            display_frame,
                            label,
                            (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )
                    else:
                        # Voor andere mensen: enkel een bolletje op het lichaam
                        cx, cy = get_body_center(keypoints_xy, keypoints_conf, (x1, y1, x2, y2))
                        cv2.circle(display_frame, (cx, cy), 10, (0, 0, 255), -1)

            cv2.putText(
                display_frame,
                f"Hands up: {hands_up_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2
            )

            cv2.imshow("Pose alleen bij handen omhoog", display_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Fout: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()