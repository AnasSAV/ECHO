"""Records of custom datasets are in the database."""
import io
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

from app.core import database
from app.services import custom_dataset_service as service
from app.services.custom_dataset_service import CustomDatasetManager


def _wav(seconds=0.5):
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(int(8000 * seconds)), 8000, format="WAV")
    return buffer.getvalue()


def test_uploads_at_the_same_time_are_all_recorded():
    manager = CustomDatasetManager(uuid.uuid4().hex)
    manager.create_dataset("mine")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: manager.add_file_to_dataset("mine", "a.wav", _wav()), range(24)))
    info = manager.get_dataset_metadata("mine")
    assert info["total_files"] == 24 and len({f["filename"] for f in info["files"]}) == 24
    assert {f.name for f in (manager.datasets_dir / "mine").iterdir()} == {f["filename"] for f in info["files"]}
    assert (info["files"][0]["duration"], info["files"][0]["sample_rate"]) == (0.5, 8000)


def test_deleting_removes_records_and_files():
    manager = CustomDatasetManager(uuid.uuid4().hex)
    manager.create_dataset("mine")
    manager.add_file_to_dataset("mine", "a.wav", _wav())
    assert manager.delete_dataset("mine") and not manager.delete_dataset("mine")
    assert database.database().query("SELECT * FROM dataset_files") == []
    assert not (manager.datasets_dir / "mine").exists()
    manager.create_dataset("mine")
    assert manager.get_dataset_metadata("mine")["total_files"] == 0


def test_datasets_of_earlier_versions_are_taken_over():
    sid = uuid.uuid4().hex
    folder = service.SESSIONS_BASE_DIR / sid / "datasets" / "old"
    folder.mkdir(parents=True)
    (folder / "a.wav").write_bytes(_wav())
    file = {"filename": "a.wav", "original_filename": "A.wav", "duration": 0.5, "size": 1, "uploaded_at": "t", "labels": {"text": "hi"}}
    (folder / "dataset_metadata.json").write_text(json.dumps(
        {"dataset_name": "old", "session_id": sid, "created_at": "2025-01-01", "files": [file], "total_files": 1}))
    broken = service.SESSIONS_BASE_DIR / sid / "datasets" / "broken"
    broken.mkdir()
    (broken / "dataset_metadata.json").write_text("{")

    assert service.import_json_datasets() == 1
    assert service.import_json_datasets() == 0
    [info] = CustomDatasetManager(sid).list_datasets()
    assert (info["dataset_name"], info["created_at"]) == ("old", "2025-01-01")
    assert info["files"] == [{**file, "sample_rate": 0}]
    assert (broken / "dataset_metadata.json").exists()
