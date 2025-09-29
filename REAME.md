# Face Recognition Attendance System

A Python-based webcam face recognition attendance system.  
Uses **MediaPipe** and **OpenCV** to detect and recognize faces from a dataset and show names in real-time.

---


## Features

- Real-time webcam face detection
- Recognizes faces based on trained dataset
- Shows recognized name directly on webcam feed
- Marks attendance automatically (logs to `attendance.csv`)
- No frontend; runs fully in Python

---

## Setup Instructions

### 1. Clone Repository

git clone https://github.com/<your-username>/<repo-name>.git
cd face_attendance_project

---

### 2.Create Virtual Environment

python -m venv venv
venv\Scripts\activate

---

### 3. Install Dependencies

pip install -r requirements.txt

---

### 4. Run in order

python prepare_dataset.py
python train_model.py
python recognize_webcam.py

Press q to quit.