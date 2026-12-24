"""Speaker identification: whether two clips are of the same person, and who sounds like whom."""
import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, failures_as_http, get_session_id
from app.api.schemas import (
    VoiceAccuracy, VoiceAccuracyRequest, VoiceComparison, VoiceComparisonRequest, VoiceSearch, VoiceSearchRequest,
)
from app.core.work import probe_lane
from app.services import voices
from app.services.dataset_service import load_metadata, resolve_file
from app.services.groups import speakers_of

router = APIRouter()

_FAILURE = "The voices could not be compared"


def _path(request: Request, clip) -> Path:
    return audio_path_or_404(request, clip.file_path, clip.dataset, clip.dataset_file)


def _known(dataset: str, files: list[str], sid: str | None) -> tuple[list[dict], list[dict], list[Path]]:
    """Rows of the dataset, voices and paths of those files whose voices are known"""
    try:
        rows = {Path(row.get("filename") or "").name: row for row in load_metadata(dataset, sid)}
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    found = []
    for name in dict.fromkeys(files):
        try:
            found.append((rows.get(Path(name).name, {"filename": name}), resolve_file(dataset, name, sid)))
        except (FileNotFoundError, ValueError):
            continue   # the job has reported it
    known = [(row, voice, path) for (row, path), voice in zip(found, voices.known_voices([p for _, p in found])) if voice]
    return [k[0] for k in known], [k[1] for k in known], [k[2] for k in known]


@router.post("/voices/compare", response_model=VoiceComparison)
async def compare_voices(http_request: Request, request: VoiceComparisonRequest):
    """How likely two clips are of the same person."""
    first, second = _path(http_request, request.first), _path(http_request, request.second)
    with failures_as_http(_FAILURE, 422):
        a, b = await asyncio.gather(voices.voice(first), voices.voice(second))
        return voices.compare(a, b)


@router.post("/voices/search", response_model=VoiceSearch)
async def search_voices(http_request: Request, request: VoiceSearchRequest):
    """
    The clips of a dataset whose voices are most like that of a clip. Looks through the files
    whose voices are known: a job of the kind `voices` computes them.
    """
    wanted_path, sid = _path(http_request, request.clip), get_session_id(http_request)
    with failures_as_http(_FAILURE, 422):
        wanted = await voices.voice(wanted_path)

        def search() -> dict:
            rows, known, paths = _known(request.dataset, request.files, sid)
            others = [i for i, path in enumerate(paths) if path.resolve() != wanted_path.resolve()]
            if not others:
                raise HTTPException(status_code=400, detail="There are no other clips to search yet")
            speakers = speakers_of(rows)
            person = None
            if request.clip.dataset == request.dataset:
                # The clip itself needn't be among the files
                own = [row for row in load_metadata(request.dataset, sid) if Path(row.get("filename") or "").name == wanted_path.name]
                person = speakers_of(own).get(wanted_path.name)
            matches = []
            for match in voices.most_alike(wanted, [known[i] for i in others], request.count):
                name = Path(rows[others[match.pop("index")]]["filename"]).name
                speaker = speakers.get(name)
                matches.append({"filename": name, "speaker": speaker,
                                "is_same": speaker == person if speaker and person else None, **match})
            return {"searched": len(others), "speaker": person, "seconds": wanted["seconds"], "matches": matches,
                    "same_searched": sum(speakers.get(paths[i].name) == person for i in others) if person else None}

        return await asyncio.to_thread(search)


@router.post("/voices/accuracy", response_model=VoiceAccuracy)
async def voice_accuracy(http_request: Request, request: VoiceAccuracyRequest):
    """How often people are told apart rightly, on a dataset that names its speakers. Needs the job `voices` first."""
    rows, known, _ = await asyncio.to_thread(_known, request.dataset, request.files, get_session_id(http_request))
    with failures_as_http("The accuracy could not be measured"):
        result = await probe_lane.run(voices.accuracy, rows, known)
        if result is None:
            raise HTTPException(status_code=400, detail="This needs a dataset whose `speaker` column names at least "
                                                        "three people with several clips each")
        return {"dataset": request.dataset, **result}
