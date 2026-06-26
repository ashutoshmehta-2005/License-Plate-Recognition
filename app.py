from ultralytics import YOLO
import cv2
import easyocr
import re
import os

# -----------------------------
# Load YOLO Model
# -----------------------------
model = YOLO("models/best.pt")

# -----------------------------
# Load EasyOCR
# -----------------------------
reader = easyocr.Reader(['en'], gpu=False)

# -----------------------------
# Create Output Folder
# -----------------------------
os.makedirs("output", exist_ok=True)

# -----------------------------
# Read Image
# -----------------------------
image = cv2.imread("data/input/car.jpg")

if image is None:
    print("❌ Image not found!")
    exit()

original = image.copy()

# -----------------------------
# Detect License Plate
# -----------------------------
results = model.predict(
    source=image,
    conf=0.35,
    verbose=False
)

count = 1

for result in results:

    for box in result.boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        confidence = float(box.conf[0])

        if confidence < 0.40:
            continue

        # Draw Bounding Box
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Crop Plate
        plate = original[y1:y2, x1:x2]

        if plate.size == 0:
            continue

        # Save Plate
        cv2.imwrite(f"output/plate_{count}.jpg", plate)

        # ==========================
        # IMAGE PREPROCESSING
        # ==========================

        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)

        gray = cv2.resize(gray, None, fx=6, fy=6)

        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        _, thresh = cv2.threshold(
            gray,
            150,
            255,
            cv2.THRESH_BINARY
        )

        cv2.imwrite(f"output/processed_{count}.jpg", thresh)

        # ==========================
        # OCR
        # ==========================

        text = reader.readtext(
            thresh,
            detail=0,
            paragraph=True,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )

        plate_number = "".join(text)

        # Remove unwanted words
        plate_number = plate_number.replace("IND", "")

        # Keep only A-Z and 0-9
        plate_number = re.sub(r'[^A-Z0-9]', '', plate_number.upper())

        # Write Text on Image
        cv2.putText(
            image,
            plate_number,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        print("\n==============================")
        print("Detected Plate :", plate_number)
        print("Confidence     :", round(confidence * 100, 2), "%")
        print("==============================")

        count += 1

# -----------------------------
# Save Final Result
# -----------------------------
cv2.imwrite("output/result.jpg", image)

cv2.imshow("License Plate Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("\n✅ Detection Completed!")
print("📂 Result saved inside OUTPUT folder.")