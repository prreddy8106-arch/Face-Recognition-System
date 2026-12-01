import cv2
import os

name = input("Enter your name: ")

folder = os.path.join("dataset", name)
os.makedirs(folder, exist_ok=True)

camera = cv2.VideoCapture(0)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

count = 0

while True:
    ret, frame = camera.read()

    if not ret:
        print("Camera not working!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray, 1.3, 5
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        count += 1

        cv2.imwrite(
            os.path.join(folder, f"{count}.jpg"),
            face
        )

        cv2.rectangle(
            frame, (x, y), (x+w, y+h),
            (0, 255, 0), 2
        )

    cv2.putText(
        frame, f"Images: {count}/50",
        (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (0, 255, 0), 2
    )

    cv2.imshow("Face Capture", frame)

    if count >= 50:
        break

    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()

print("Face images captured successfully!")
