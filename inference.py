from ultralytics import YOLO
import cv2

# Завантажуємо навчену модель
model = YOLO('best.pt')

cap = cv2.VideoCapture('sample_match.mp4')

while True:
    # Читаємо кадр з відео
    success, frame = cap.read()
    if not success:
        break

    # Робимо детекцію на кадрі
    results = model(frame, stream=True)

    # Обробляємо результати і малюємо рамки
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Отримуємо координати рамки
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2) # конвертуємо в цілі числа

            # Малюємо прямокутник
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            # Додаємо клас і впевненість
            conf = round(float(box.conf[0]), 2)
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            label = f'{class_name} {conf}'
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

    # Показуємо кадр у вікні
    cv2.imshow("YOLO Live Demo", frame)

    # Вихід по натисканню 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()