import numpy as np
import pytest

import database.db
from database.crud import create_user, get_access_logs, get_all_users
from recognition.recognizer import FaceRecognizer
from recognition.similarity import cosine_similarity
from scripts.init_db import create_tables


@pytest.fixture(autouse=True)
def temp_database(tmp_path, monkeypatch):
    monkeypatch.setattr(database.db, "DATABASE_PATH", str(tmp_path / "test.db"))
    create_tables()


def unit(index):
    vector = np.zeros(128, dtype=np.float32)
    vector[index] = 1
    return vector


def test_cosine_similarity():
    assert cosine_similarity(unit(0), unit(0)) == pytest.approx(1)
    assert cosine_similarity(unit(0), unit(1)) == pytest.approx(0)
    assert cosine_similarity(unit(0), np.zeros(128)) == 0


def test_embedding_survives_database():
    vector = np.random.default_rng(0).normal(size=128).astype(np.float32)
    create_user("Test", vector)
    np.testing.assert_array_equal(get_all_users()[0].embedding, vector)


def test_empty_database_recognizes_nobody():
    assert not FaceRecognizer().recognize(unit(0)).is_recognized


def test_known_and_unknown_face():
    create_user("Ada", unit(0))
    create_user("Efe", unit(1))
    known = FaceRecognizer().recognize(unit(1))
    assert known.is_recognized and known.matched_user.name == "Efe"
    unknown = FaceRecognizer().recognize(unit(5))
    assert not unknown.is_recognized and unknown.matched_user is None


def test_threshold_is_used():
    create_user("Ada", unit(0))
    close = unit(0) + 0.75 * unit(1)  # cosine similarity 0.8
    assert not FaceRecognizer(threshold=0.9).recognize(close).is_recognized
    assert FaceRecognizer(threshold=0.7).recognize(close).is_recognized


def test_access_is_logged(tmp_path, monkeypatch):
    import app_logging.access_logger as access

    monkeypatch.setattr(access, "LOG_FILE", str(tmp_path / "access.log"))
    create_user("Yasaklı", unit(0), is_authorized=False)
    decision = access.AccessLogger().log_access(FaceRecognizer().recognize(unit(0)))
    assert decision.status is access.AccessStatus.DENIED
    assert get_access_logs()[0].access_granted is False
