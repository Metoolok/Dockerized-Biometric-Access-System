"""Dlib model dosyalarını models/ klasörüne indirir: python scripts/download_models.py"""
import bz2
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import DLIB_PREDICTOR_PATH, DLIB_RECOGNITION_MODEL_PATH, MODELS_DIR

BASE_URL = "https://github.com/davisking/dlib-models/raw/master/"


def download(path: str) -> None:
    if os.path.exists(path):
        print(f"Zaten var: {path}")
        return
    url = f"{BASE_URL}{os.path.basename(path)}.bz2"
    print(f"İndiriliyor: {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        data = bz2.decompress(response.read())
    # Yarım kalan indirme model sanılmasın diye önce geçici dosyaya yazılır.
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    download(DLIB_PREDICTOR_PATH)
    download(DLIB_RECOGNITION_MODEL_PATH)
    print("Modeller hazır.")
