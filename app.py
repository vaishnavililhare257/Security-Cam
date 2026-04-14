import cv2
import os
import time
import smtplib
import threading
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders

# Email Config
EMAIL_SENDER = ""
EMAIL_PASSWORD = ""   # App password from Gmail
EMAIL_RECEIVER = ""

# Email sending function
def send_alert_email(image_path):
    msg = MIMEMultipart()
    msg["From"] = EMAIL_SENDER
    msg["To"] = EMAIL_RECEIVER
    msg["Subject"] = "⚠️ Alert: Motion + Face Detected"

    body = "Motion and face detected. Image is attached."
    msg.attach(MIMEText(body, "plain"))

    try:
        with open(image_path, "rb") as f:
            mime = MIMEBase("image", "jpg", filename=os.path.basename(image_path))
            mime.add_header("Content-Disposition", "attachment", filename=os.path.basename(image_path))
            mime.set_payload(f.read())
            encoders.encode_base64(mime)
            msg.attach(mime)
    except Exception as e:
        print(f"[!] Image attach failed: {e}")
        return

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(EMAIL_SENDER, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"[📧] Email with photo sent to {EMAIL_RECEIVER}")
    except Exception as e:
        print(f"[!] Failed to send email: {e}")

# Create directories
os.makedirs("detected_faces", exist_ok=True)
os.makedirs("recorded_videos", exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
ret, frame1 = cap.read()
ret, frame2 = cap.read()

cooldown = 5  # seconds between alerts
last_event_time = time.time() - cooldown
record_duration = 5  # seconds
fps = 20
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

recording = False
video_writer = None
record_end_time = 0

while cap.isOpened():
    diff = cv2.absdiff(frame1, frame2)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray_diff, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)

    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    motion_detected = False

    for contour in contours:
        if cv2.contourArea(contour) < 1500:
            continue
        motion_detected = True
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)

    if motion_detected:
        gray_frame = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=6, minSize=(80, 80))

        if len(faces) > 0 and (time.time() - last_event_time > cooldown):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            image_path = f"detected_faces/alert_{timestamp}.jpg"
            video_path = f"recorded_videos/event_{timestamp}.avi"

            for (x, y, w, h) in faces:
                cv2.rectangle(frame1, (x, y), (x + w, y + h), (255, 0, 0), 2)

            cv2.imwrite(image_path, frame1)
            print(f"[+] Snapshot saved: {image_path}")

            # Start recording
            video_writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (frame_width, frame_height))
            record_end_time = time.time() + record_duration
            recording = True
            print(f"[🎥] Video recording started: {video_path}")

            # Send alert
            threading.Thread(target=send_alert_email, args=(image_path,)).start()
            last_event_time = time.time()

    if recording:
        video_writer.write(frame1)
        if time.time() > record_end_time:
            recording = False
            video_writer.release()
            print(f"[✔️] Video recording ended.")

    cv2.imshow("Surveillance", frame1)
    frame1 = frame2
    ret, frame2 = cap.read()

    if cv2.waitKey(1) == 27:
        break

cap.release()
if video_writer:
    video_writer.release()
cv2.destroyAllWindows()
