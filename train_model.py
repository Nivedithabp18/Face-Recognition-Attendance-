# train_model.py
import face_recognition
import os
import pickle

# Paths
DATASET_PATH = 'dataset/processed/train'  # Use the processed train folder
ENCODING_FILE = 'models/encodings.pkl'

# Ensure models folder exists
os.makedirs(os.path.dirname(ENCODING_FILE), exist_ok=True)

def encode_faces(dataset_path=DATASET_PATH, encoding_file=ENCODING_FILE):
    face_encodings = {}

    for person in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person)
        if not os.path.isdir(person_folder):
            continue
        embeddings = []
        for img_file in os.listdir(person_folder):
            img_path = os.path.join(person_folder, img_file)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                embeddings.append(encodings[0])
        if embeddings:
            # Use mean encoding per person
            face_encodings[person] = sum(embeddings) / len(embeddings)
            print(f"Encoded {person} with {len(embeddings)} images.")

    # Save encodings
    with open(encoding_file, 'wb') as f:
        pickle.dump(face_encodings, f)

    print(f"\nAll face embeddings saved to {encoding_file}.")

if __name__ == "__main__":
    encode_faces()
