"""
The datasets the application knows. One is offered once its files are in Backend/data, where
scripts/get_datasets.sh (samples) and scripts/get_datasets.py (everything else) put them.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

# Resolve paths relative to repo structure: Backend/data/
DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class DatasetSpec:
    id: str
    label: str
    about: str
    emotions: bool                    # labelled with emotions; otherwise it is for speech recognition
    license: str
    url: str
    language: str = "en"              # as Whisper calls it
    folder: Optional[str] = None      # in Backend/data; the id unless given
    metadata: str = "metadata.csv"
    sample_of: Optional[str] = None   # the full dataset, which is offered instead when it is there

    @property
    def directory(self) -> Path:
        return DATA_DIR / (self.folder or self.id)


_CAMEO = "https://huggingface.co/datasets/amu-cai/CAMEO"
_FLEURS = "https://huggingface.co/datasets/google/fleurs"


def _fleurs(code: str, language: str) -> DatasetSpec:
    return DatasetSpec(f"fleurs-{code}", f"FLEURS {language}", f"sentences from Wikipedia, read in {language}", False,
                       "CC BY 4.0", _FLEURS, code)


DATASETS: Dict[str, DatasetSpec] = {spec.id: spec for spec in (
    # Emotion, English
    DatasetSpec("crema-d", "CREMA-D (sample)", "144 acted clips, 6 emotions", True, "ODbL 1.0",
                "https://github.com/CheyneyComputerScience/CREMA-D", folder="crema_d_subset",
                metadata="crema_d_subset_metadata.csv", sample_of="crema-d-full"),
    DatasetSpec("crema-d-full", "CREMA-D", "91 actors, 12 sentences, 6 emotions", True, "ODbL 1.0",
                "https://github.com/CheyneyComputerScience/CREMA-D"),
    DatasetSpec("ravdess", "RAVDESS (sample)", "144 acted clips, 8 emotions", True, "CC BY-NC-SA 4.0",
                "https://zenodo.org/records/1188976", folder="ravdess_subset",
                metadata="ravdess_subset_metadata.csv", sample_of="ravdess-full"),
    DatasetSpec("ravdess-full", "RAVDESS", "24 actors, 2 sentences, 8 emotions", True, "CC BY-NC-SA 4.0",
                "https://zenodo.org/records/1188976"),
    DatasetSpec("tess", "TESS", "single words by an older and a younger woman, 7 emotions", True, "CC BY-NC 4.0",
                "https://doi.org/10.5683/SP2/E8H2MF"),
    DatasetSpec("enterface", "eNTERFACE", "42 people of 14 nations reacting to stories, 6 emotions", True, "MIT", _CAMEO),
    DatasetSpec("jl-corpus", "JL Corpus", "New Zealand English, 10 emotions, some of them subtle", True, "CC0", _CAMEO),
    DatasetSpec("emns", "EMNS", "one British narrator, 8 emotions including sarcasm", True, "Apache 2.0", _CAMEO),
    # Emotion, other languages
    DatasetSpec("emodb", "EmoDB", "10 German actors, 7 emotions", True, "CC BY 4.0",
                "https://zenodo.org/records/17651657", "de"),
    DatasetSpec("pavoque", "PAVOQUE", "one German actor, 5 styles", True, "CC BY-NC-SA 4.0", _CAMEO, "de"),
    DatasetSpec("cafe", "CaFE", "12 actors from Québec, 7 emotions", True, "CC BY-NC-SA 4.0", _CAMEO, "fr"),
    DatasetSpec("oreau", "Oréau", "32 French speakers, 7 emotions", True, "CC BY 4.0", _CAMEO, "fr"),
    DatasetSpec("emozionalmente", "Emozionalmente", "431 Italian amateurs, 7 emotions", True, "CC BY 4.0", _CAMEO, "it"),
    DatasetSpec("mesd", "MESD", "Mexican Spanish words by adults and children, 6 emotions", True, "CC BY 4.0", _CAMEO, "es"),
    DatasetSpec("nemo", "nEMO", "9 Polish actors, 6 emotions", True, "CC BY-NC-SA 4.0", _CAMEO, "pl"),
    DatasetSpec("resd", "RESD", "acted Russian dialogues, 7 emotions", True, "MIT", _CAMEO, "ru"),
    DatasetSpec("subesco", "SUBESCO", "20 Bengali speakers, 7 emotions", True, "CC BY 4.0", _CAMEO, "bn"),
    # Speech recognition
    DatasetSpec("common-voice", "Common Voice", "100 short sentences read by volunteers", False, "CC0",
                "https://commonvoice.mozilla.org", folder="common_voice_valid_dev",
                metadata="common_voice_valid_data_metadata.csv"),
    DatasetSpec("librispeech", "LibriSpeech", "audiobooks, clear recordings", False, "CC BY 4.0",
                "https://www.openslr.org/12"),
    DatasetSpec("librispeech-other", "LibriSpeech (difficult)", "audiobooks that are harder to understand", False,
                "CC BY 4.0", "https://www.openslr.org/12"),
    DatasetSpec("edacc", "EdAcc", "real conversations in English with 24 accents", False, "CC BY-SA 4.0",
                "https://groups.inf.ed.ac.uk/edacc/"),
    _fleurs("ta", "Tamil"), _fleurs("hi", "Hindi"), _fleurs("ar", "Arabic"),
    _fleurs("es", "Spanish"), _fleurs("fr", "French"), _fleurs("de", "German"),
)}
