from ultralytics import YOLO
import cv2

# Cargar el modelo YOLO (la primera vez puede tardar)
model = YOLO("yolo11s.pt")


# Abrir la cámara (0 suele ser la webcam principal)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: no se pudo abrir la cámara.")
    exit()

from ultralytics import YOLO
import cv2

model = YOLO("yolo11s.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: no se pudo abrir la cámara.")
    exit()

CONF_THRESHOLD = 0.5  # solo aceptamos predicciones con confianza > 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, stream=True)

    for r in results:
        # r.boxes contiene las cajas detectadas
        for box in r.boxes:
            conf = float(box.conf[0])      # confianza
            cls = int(box.cls[0])         # índice de clase
            label = model.names[cls]      # nombre de la clase

            if conf < CONF_THRESHOLD:
                continue  # saltamos predicciones poco seguras

            # Dibujar caja y texto manualmente
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f"{label} {conf:.2f}"
            cv2.putText(frame, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow("YOLO Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
