import cv2
import os
import numpy as np
import json

faces = []
labels = []
names = {}

dataset_path = "dataset"

label_id = 0

for person in sorted(os.listdir(dataset_path)):

    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    names[label_id] = person

    for image_name in os.listdir(person_path):

        image_path = os.path.join(
            person_path, image_name
        )

        image = cv2.imread(
            image_path, cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            continue

        image = cv2.resize(image, (200, 200))

        faces.append(image)
        labels.append(label_id)

    label_id += 1

if len(faces) == 0:
    print("No training images found!")
else:
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    recognizer.train(
        faces, np.array(labels)
    )

    os.makedirs("model", exist_ok=True)

    recognizer.save("model/face_model.yml")

    with open("model/names.json", "w") as file:
        json.dump(names, file)

    print("Model trained successfully!")
