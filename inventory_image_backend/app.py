from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import numpy as np
import cv2
import smtplib
from email.message import EmailMessage
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load YOLO model
model = YOLO("best.pt")  # keep best.pt in same folder

email_sent = False

def send_email(image_path):
    sender_email = "ywagh5388@gmail.com"
    receiver_email = "ywagh5388@gmail.com"
    app_password = "csut nrkg kdvm hlqa"  # NOT your normal password

    msg = EmailMessage()
    msg["Subject"] = "⚠️ Low Inventory Alert"
    msg["From"] = sender_email
    msg["To"] = receiver_email

    msg.set_content(
    "Low inventory has been detected on the monitored shelf.\n"
    "Please review the stock levels and take necessary action immediately."
    )

    # Attach image
    with open(image_path, "rb") as f:
        img_data = f.read()
        msg.add_attachment(img_data, maintype="image", subtype="jpeg", filename="low.jpg")

    # Send email
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(sender_email, app_password)
        smtp.send_message(msg)

@app.post("/detect-shelf")
async def detect_shelf(file: UploadFile = File(...)):
    image_bytes = await file.read()
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(img, conf=0.25)

    detections = []
    for r in results:
        boxes = r.boxes
        for b in boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            conf = float(b.conf[0])
            cls = int(b.cls[0])
            label = model.names[cls]  # "low" or "full"

            detections.append({
                "label": label,
                "confidence": round(conf, 3),
                "bbox": [int(x1), int(y1), int(x2), int(y2)]
            })

    # If any "low" found => alert true
    global email_sent

    alert = any(d["label"] == "low" for d in detections)

    if alert and not email_sent:
        image_path = "low_detected.jpg"
        cv2.imwrite(image_path, img)

        send_email(image_path)

        email_sent = True

    return {
        "success": True,
        "alert": alert,
        "detections": detections
    }
