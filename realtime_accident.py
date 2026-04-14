from ultralytics import YOLO
import cv2
import numpy as np
import datetime
import smtplib
from email.mime.text import MIMEText

# ===============================
# CONFIGURATION
# ===============================
VIDEO_PATH = r"C:\Users\venun\OneDrive\Desktop\Accident Detection\Sample_accident_video.mp4"
OUTPUT_VIDEO = "output_detected.mp4"

IOU_THRESHOLD = 0.7
ALERT_COOLDOWN = 30
CONSECUTIVE_FRAMES = 3

vehicle_classes = [2, 3, 5, 7]

# ===============================
# EMAIL CONFIGURATION
# ===============================
SENDER_EMAIL = "saathvikkukkadapu@gmail.com"
RECEIVER_EMAIL = "saathvikkukkadapu@gmail.com"
APP_PASSWORD = "glwytetjkutsthzb"

def send_email_alert(message):
    msg = MIMEText(message)
    msg["Subject"] = "🚨 Accident Alert Detected"
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print("Email alert sent successfully.")
    except Exception as e:
        print("Email sending failed:", e)

# ===============================
# INITIALIZATION
# ===============================
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    20.0,
    (int(cap.get(3)), int(cap.get(4)))
)

previous_centroids = {}
speed_history = {}
collision_counter = 0
last_alert_time = None

# ===============================
# HELPER FUNCTIONS
# ===============================
def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])

    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def calculate_distance(p1, p2):
    return np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

# ===============================
# MAIN LOOP
# ===============================
while cap.isOpened():

    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    boxes = []
    current_centroids = {}

    for r in results:
        for i, box in enumerate(r.boxes):
            cls_id = int(box.cls[0])
            if cls_id in vehicle_classes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes.append((x1, y1, x2, y2))

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                current_centroids[i] = (cx, cy)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.circle(frame, (cx, cy), 4, (255,0,0), -1)

    sudden_stop_flag = False
    collision_flag = False

    # Sudden stop logic
    for obj_id in current_centroids:
        if obj_id in previous_centroids:
            prev = previous_centroids[obj_id]
            curr = current_centroids[obj_id]

            distance = calculate_distance(prev, curr)

            if obj_id not in speed_history:
                speed_history[obj_id] = []

            speed_history[obj_id].append(distance)

            if len(speed_history[obj_id]) > 5:
                speed_history[obj_id].pop(0)

            if len(speed_history[obj_id]) == 5:
                avg_prev = np.mean(speed_history[obj_id][:3])
                avg_recent = np.mean(speed_history[obj_id][3:])
                if avg_prev > 5 and avg_recent < 2:
                    sudden_stop_flag = True

    # IoU collision logic
    frame_collision_detected = False
    for i in range(len(boxes)):
        for j in range(i+1, len(boxes)):
            iou = calculate_iou(boxes[i], boxes[j])
            if iou > IOU_THRESHOLD:
                frame_collision_detected = True

    if frame_collision_detected:
        collision_counter += 1
    else:
        collision_counter = 0

    if collision_counter >= CONSECUTIVE_FRAMES:
        collision_flag = True

    accident_flag = False
    if collision_flag and sudden_stop_flag:
        accident_flag = True

    # ALERT SYSTEM
    if accident_flag:
        cv2.putText(frame, "ACCIDENT DETECTED!",
                    (50, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0,0,255), 4)

        now = datetime.datetime.now()

        if last_alert_time is None or (now - last_alert_time).seconds > ALERT_COOLDOWN:
            last_alert_time = now

            alert_message = f"""
=============================
ACCIDENT ALERT
Time: {now}
Location: Camera_01
=============================
"""

            print(alert_message)

            with open("alert_log.txt", "a", encoding="utf-8") as f:
                f.write(alert_message + "\n")

            cv2.imwrite(f"accident_frame_{now.strftime('%H%M%S')}.jpg", frame)

            send_email_alert(alert_message)

    previous_centroids = current_centroids
    out.write(frame)

    cv2.imshow("Accident Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing Complete.")