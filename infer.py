import cv2
import numpy as np
import time
from ultralytics import YOLO

model = YOLO("best.pt").to("cuda:0")
cap = cv2.VideoCapture('videos/vid.mp4')
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
delay = 1 / fps + 0.
paused = False
frame_idx = 0
speed_multiplier = 1.0
scale = 1

while True:
    if not paused or frame_idx != int(cap.get(cv2.CAP_PROP_POS_FRAMES)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        success, frame = cap.read()
        if not success:
            break

        start = time.time()
        results = model(frame)
        r = results[0]

        if r.keypoints is not None and len(r.keypoints.xy) > 0:
            kpts = r.keypoints.xy[0].cpu()
            p1, p2, p3 = kpts[:3].numpy()
            v1 = p1 - p2
            v2 = p3 - p2
            angle = np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))))
            for idx, (x, y) in enumerate(kpts):
                cv2.circle(frame, (int(x), int(y)), 5, (0,0,255), -1)
                cv2.putText(frame, str(idx), (int(x)+5, int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            cv2.putText(frame, f"Angle: {angle:.1f}", (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
            cv2.line(frame, tuple(p1.astype(int)), tuple(p2.astype(int)), (255,0,0), 2)
            cv2.line(frame, tuple(p3.astype(int)), tuple(p2.astype(int)), (255,0,0), 2)

        frame = cv2.resize(frame, (0,0), fx=scale, fy=scale)
        cv2.imshow("Pose + Angle", frame)
        elapsed = time.time() - start
        sleep_time = max(0, delay*speed_multiplier - elapsed)
        time.sleep(sleep_time)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == 32:
        paused = not paused
    elif key == 81:
        frame_idx = max(frame_idx - 1, 0)
    elif key == 83:
        frame_idx = min(frame_idx + 1, frame_count-1)
    elif key == 82:
        speed_multiplier = max(0.1, speed_multiplier - 0.1)
    elif key == 84:
        speed_multiplier += 0.1


    if not paused:
        frame_idx += 1

cap.release()
cv2.destroyAllWindows()