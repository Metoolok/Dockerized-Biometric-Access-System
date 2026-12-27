# Dockerized Biometric Access System

Recognises a face on camera and decides whether to grant access. Every attempt is saved to a database.

https://github.com/user-attachments/assets/e5533b2a-7a7d-4173-b5fd-93cb0884c81a

https://github.com/user-attachments/assets/962665de-7181-4261-8823-ca62d5722598

https://github.com/user-attachments/assets/ad3a7fed-faba-41fd-9968-e944b1481330

## How it works

1. **Detect:** dlib finds the face, on every third frame at half size to keep the video fluent.
2. **Align:** 68 landmarks give the eye positions, and the face is rotated until the eyes are level.
3. **Embed:** dlib's ResNet-based model turns the face into 128 numbers.
4. **Match:** the vector is compared with every enrolled user by cosine similarity. A match needs at least 0.90 (`SIMILARITY_THRESHOLD` in `config/settings.py`).
5. **Decide:** granted, denied (known but not authorised) or unknown. The result goes to SQLite and a log file.

The detector and the embedding model are ready-made dlib models. The alignment, matching, access rules and storage are written in this project.

## Run it

```bash
git clone https://github.com/Metoolok/Dockerized-Biometric-Access-System.git
cd Dockerized-Biometric-Access-System
pip install -r requirements.txt        # building dlib needs CMake and a C++ compiler
python scripts/download_models.py      # downloads the two dlib models

python scripts/enroll_user.py          # enrol a face
python main.py                         # start recognition, press q to quit
```

### With Docker

Needs Linux with a webcam and an X11 desktop.

```bash
xhost +local:docker
docker compose build
docker compose run --rm face-system python scripts/enroll_user.py
docker compose up
```

## Tests

```bash
pip install pytest
pytest
```

They cover matching, the threshold, the database and the access decision, and need no camera.

## Limits

- There is no liveness check, so a photo of an enrolled person could be accepted.
- The 0.90 threshold was chosen by hand. False accept and false reject rates have not been measured.
- Face vectors are personal data. They are stored unencrypted in `data/`, which is kept out of Git.

## Project layout

```
vision/        face detection, alignment, embedding
recognition/   similarity and matching
database/      SQLite tables and queries
app_logging/   access decision and log
scripts/       model download, enrolment, database setup
```

Metin Mert Turan, AI engineering student
