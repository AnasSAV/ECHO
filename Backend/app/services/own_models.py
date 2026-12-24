"""
Models of users: a Hugging Face repository that one session uses, and that isn't kept here.

The files are downloaded to a temporary folder, loaded into memory and deleted at once. After a
while without use the model leaves the memory too, and is downloaded again when it is needed.
Everything known about it, including the token for a private repository, is in memory only.

Repositories come from strangers. Of their files only the weights in the safetensors format and
a few text files are taken, none of which can contain code.
"""
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import httpx
import torch
from huggingface_hub import HfApi, constants
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, OfflineModeIsEnabled, RepositoryNotFoundError, RevisionNotFoundError

from app.core.settings import settings
from app.core.work import drop_lane
from app.services import results
from app.services.model_registry import EMOTION, OWN, REPOSITORY, TRANSCRIPTION, ModelSpec, own_specs

logger = logging.getLogger(__name__)

State = Literal["loading", "ready", "asleep", "failed"]

_TEXT_FILES = {
    "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "merges.txt", "normalizer.json", "added_tokens.json", "special_tokens_map.json",
}
_MAX_TEXT_FILE = 20 * 1024 * 1024
_WEIGHTS, _INDEX = "model.safetensors", "model.safetensors.index.json"
_SHARD = re.compile(r"model-\d{5}-of-\d{5}\.safetensors")
_CLASSIFIERS = ("wav2vec2", "hubert", "wavlm")
_FOLDER = "echo-model-"
_ATTEMPTS = 5


class OwnModelError(ValueError):
    """Why a model can't be used, in words for its owner."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class _File:
    name: str
    size: int
    sha256: Optional[str]


@dataclass
class OwnModel:
    spec: ModelSpec
    sid: str = field(repr=False)
    revision: str
    files: list[_File] = field(repr=False)
    token: Optional[str] = field(repr=False)
    state: State = "loading"
    done_bytes: int = 0
    error: Optional[str] = None
    labels: Optional[list[str]] = None      # of an emotion model
    bundle: Any = field(default=None, repr=False)
    last_used: float = field(default_factory=time.monotonic)
    removed: threading.Event = field(default_factory=threading.Event, repr=False)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def total_bytes(self) -> int:
        return sum(file.size for file in self.files)


_models: dict[str, OwnModel] = {}
_lock = threading.Lock()


# --- What a repository holds ----------------------------------------------------------

def parse_source(text: str) -> tuple[str, Optional[str]]:
    """Repository and revision of "owner/name" or of a link to a model's page."""
    text = re.sub(r"^(https?://)?(www\.)?(huggingface\.co|hf\.co)/", "", text.strip()).split("?")[0].strip("/")
    source, _, rest = text.partition("/tree/")
    if not REPOSITORY.fullmatch(source) or ".." in source or len(source) > 200:
        raise OwnModelError("Give the model as owner/name, or as the link to its page on Hugging Face")
    if rest and not re.fullmatch(r"[\w.-]{1,100}", rest):
        raise OwnModelError("Give the link to the model's main page or to one of its branches")
    return source, rest or None


_transport: Optional[httpx.BaseTransport] = None   # the network, unless a test puts something else here


def _client(token: Optional[str]) -> httpx.Client:
    # The token goes to Hugging Face only: httpx leaves it out when it is redirected to another host
    headers = {"Accept-Encoding": "identity", **({"Authorization": f"Bearer {token}"} if token else {})}
    return httpx.Client(headers=headers, follow_redirects=True, timeout=30, transport=_transport)


def _address(source: str, revision: str, name: str) -> str:
    return f"{constants.ENDPOINT}/{source}/resolve/{revision}/{name}"


def _files_of(source: str, siblings: list) -> list[_File]:
    """The files to download, or why the repository can't be used."""
    by_name = {s.rfilename: _File(s.rfilename, s.size or 0, s.lfs.sha256 if s.lfs else None) for s in siblings}
    if "config.json" not in by_name:
        raise OwnModelError(f"{source} has no config.json, so it doesn't look like a Transformers model")
    if _WEIGHTS in by_name:
        weights = [by_name[_WEIGHTS]]
    elif _INDEX in by_name:
        weights = [by_name[_INDEX], *(file for name, file in by_name.items() if _SHARD.fullmatch(name))]
    else:
        raise OwnModelError(
            f"{source} has no model.safetensors. Only this format is accepted, as others can contain code. "
            "Saving the model again with a recent version of Transformers (save_pretrained, push_to_hub) creates it")
    texts = [file for name, file in by_name.items() if name in _TEXT_FILES]
    if any(file.size > _MAX_TEXT_FILE for file in [*texts, *weights] if not file.name.endswith(".safetensors")):
        raise OwnModelError(f"A configuration file of {source} is too large")
    limit = settings.OWN_MODEL_MAX_MB
    size = sum(file.size for file in weights) / 1024**2
    if size > limit:
        raise OwnModelError(f"{source} has {size / 1024:.1f} GB of weights; at most {limit / 1024:.3g} GB are possible")
    return [*texts, *weights]


def _task_of(source: str, config: Any) -> str:
    """What a model does, from its config.json."""
    if not isinstance(config, dict):
        raise OwnModelError(f"The config.json of {source} isn't valid")
    kind, made_for = config.get("model_type"), " ".join(map(str, config.get("architectures") or []))
    if config.get("quantization_config"):
        raise OwnModelError(f"{source} is quantized, which isn't supported. Use the original weights")
    # Sizes that no real speech model has would fill the memory before the weights are looked at
    numbers = [v for v in config.values() if isinstance(v, int)]
    layers = [v for k, v in config.items() if k.endswith("layers") and isinstance(v, int)]
    lists = [v for v in config.values() if isinstance(v, (list, dict))]
    if max(numbers, default=0) > 1_000_000 or max(layers, default=0) > 100 or max(map(len, lists), default=0) > 5000:
        raise OwnModelError(f"The config.json of {source} describes a model that is too large")
    if kind == "whisper" and "Classification" not in made_for:
        return TRANSCRIPTION
    if kind in _CLASSIFIERS and (config.get("id2label") or "SequenceClassification" in made_for):
        return EMOTION
    what = {"whisper": "a Whisper model with a classifier"}.get(kind) or \
        (f"a {kind} model without emotions to choose from" if kind in _CLASSIFIERS else f"a {kind} model")
    raise OwnModelError(f"{source} is {what}. Whisper models for transcription, and emotion classifiers based on "
                        "Wav2Vec2, HuBERT or WavLM can be used")


def _refuse_incomplete(source: str, task: str, files: list[_File]) -> None:
    names = {file.name for file in files}
    missing = [] if names & {"preprocessor_config.json", "processor_config.json"} else ["preprocessor_config.json"]
    if task == TRANSCRIPTION and not ("tokenizer.json" in names or {"vocab.json", "merges.txt"} <= names):
        missing.append("tokenizer.json")
    if missing:
        raise OwnModelError(f"{source} has no {' and no '.join(missing)}, which say how the model reads audio and writes "
                            "text. Saving the processor next to the model (processor.push_to_hub) adds them")


def _look_up(text: str, token: Optional[str], sid: str) -> OwnModel:
    """Everything about a repository that is known before its weights are downloaded."""
    source, revision = parse_source(text)
    token = (token or "").strip() or None
    if token and not re.fullmatch(r"[\x21-\x7e]{1,500}", token):
        raise OwnModelError("This isn't a Hugging Face token")
    try:
        # token=False: without one of the user's, the server's own must not open its private models to them
        info = HfApi().model_info(source, revision=revision, files_metadata=True, token=token or False, timeout=20)
        files = _files_of(source, info.siblings or [])
        with _client(token) as client:
            answer = client.get(_address(source, info.sha, "config.json"))
        if answer.status_code in (401, 403):
            raise OwnModelError(_locked(source, token))
        answer.raise_for_status()
        config = answer.json()
    except GatedRepoError:
        raise OwnModelError(_locked(source, token))
    except RevisionNotFoundError:
        raise OwnModelError(f"{source} has no version called {revision}")
    except RepositoryNotFoundError:
        raise OwnModelError(f"There is no model {source} that this token can open" if token else
                            f"There is no public model {source} on Hugging Face. A private one needs a token")
    except OfflineModeIsEnabled:
        raise OwnModelError("This server works offline and can't reach Hugging Face", 503)
    except (HfHubHTTPError, httpx.HTTPError) as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 401:
            raise OwnModelError("Hugging Face doesn't accept this token")
        logger.warning("Could not look up a model: %s", type(e).__name__)
        raise OwnModelError("Hugging Face didn't answer. Try again in a moment", 502)
    except json.JSONDecodeError:
        raise OwnModelError(f"The config.json of {source} isn't valid")
    # The same for the same version in the same session, so links and results stay valid when it is added again
    key = hashlib.sha256(f"{sid} {source} {info.sha}".encode()).hexdigest()[:16]
    task = _task_of(source, config)
    _refuse_incomplete(source, task, files)
    spec = ModelSpec(OWN + key, source.split("/")[1], task, source)
    return OwnModel(spec, sid, info.sha, files, token)


def _locked(source: str, token: Optional[str]) -> str:
    return (f"This token may not open {source}. Accept its conditions on Hugging Face, and give the token access to it"
            if token else f"{source} is only open to those who accepted its conditions on Hugging Face. Add a token")


# --- Which models there are -------------------------------------------------------------

def of_session(sid: Optional[str]) -> Optional[OwnModel]:
    return next((own for own in list(_models.values()) if own.sid == sid), None)


def get(model_id: str, sid: Optional[str]) -> OwnModel:
    """A model of this session; others' models don't exist as far as it can tell."""
    own = _models.get(model_id)
    if own is None or own.sid != sid:
        raise OwnModelError("This model isn't on the server any more. Add it again under “Own model”", 404)
    return own


def _take_a_place(own: OwnModel) -> None:
    """With `_lock` held. Models in memory, or on their way there, are limited."""
    taken = sum(other.state in ("loading", "ready") for other in _models.values() if other.sid != own.sid)
    if taken >= settings.OWN_MODELS_AT_ONCE:
        raise OwnModelError("Others are using their own models right now, and the server has no room for more. "
                            "Try again later", 503)
    own.state, own.done_bytes, own.error = "loading", 0, None


def add(sid: str, source: str, token: Optional[str]) -> OwnModel:
    """Makes a repository the session's model, in place of the one it had. Loading it is up to the caller."""
    if settings.OWN_MODELS_AT_ONCE < 1:
        raise OwnModelError("This server doesn't take models of users", 403)
    new = _look_up(source, token, sid)
    old = _models.get(new.spec.id)
    if old is not None and old.state != "failed":
        old.token = new.token
        if old.state == "asleep":
            with _lock:
                _take_a_place(old)
        return old
    with _lock:
        _take_a_place(new)
        replaced = of_session(sid)
        if replaced is not None:
            _forget(replaced)
        _models[new.spec.id] = new
        own_specs[new.spec.id] = new.spec
    if replaced is not None:
        _clean_up(replaced)
    return new


def remove(own: OwnModel) -> None:
    """Deletes a model and its results."""
    with _lock:
        _forget(own)
    _clean_up(own)


def _forget(own: OwnModel) -> None:
    own.removed.set()
    own.token = own.bundle = None
    if _models.get(own.spec.id) is own:
        del _models[own.spec.id], own_specs[own.spec.id]


def _clean_up(own: OwnModel) -> None:
    from app.services.whisper_analysis import forget_recent   # which needs the models itself
    forget_recent(own.spec.id)
    drop_lane(own.spec.id)
    if own.spec.id not in own_specs:
        results.forget(own.spec.id)
    _free_memory()


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --- Loading ------------------------------------------------------------------------------

def bundle(model_id: str, build: Callable[[str], Any]) -> Any:
    """The loaded model. If it isn't in memory, it is downloaded, and `build` makes it from its folder."""
    own = _models.get(model_id)
    if own is None:
        raise OwnModelError("This model was removed", 404)
    with own.lock:
        own.last_used = time.monotonic()
        if own.state == "failed":
            raise OwnModelError(own.error)
        if own.bundle is None:
            if own.state == "asleep":
                with _lock:
                    _take_a_place(own)
            own.bundle = _load(own, build)
            own.state, own.last_used = "ready", time.monotonic()
            own.labels = getattr(own.bundle, "labels", None)
            if own.removed.is_set():
                own.bundle = None
                raise OwnModelError("This model was removed", 404)
        return own.bundle


def _load(own: OwnModel, build: Callable[[str], Any]) -> Any:
    source = own.spec.source
    try:
        if shutil.disk_usage(tempfile.gettempdir()).free < own.total_bytes + 1024**3:
            raise OwnModelError("The server has no space to download this model")
        logger.info("Downloading a user's model (%.0f MB)", own.total_bytes / 1024**2)
        with tempfile.TemporaryDirectory(prefix=f"{_FOLDER}{os.getpid()}-", ignore_cleanup_errors=True) as folder:
            _download(own, Path(folder))
            try:
                return build(folder)
            except torch.cuda.OutOfMemoryError:
                raise OwnModelError("The server's graphics card has no room for this model right now")
            except OwnModelError:
                raise
            except Exception as e:
                logger.info("A user's model could not be loaded", exc_info=True)
                reason = str(e).replace(folder, source).strip().split("\n")[0][:300]
                raise OwnModelError(f"{source} could not be loaded: {reason or type(e).__name__}")
    except OwnModelError as e:
        own.state, own.error = "failed", str(e)
        _free_memory()
        raise
    except Exception:
        logger.exception("A user's model could not be downloaded")
        own.state, own.error = "failed", f"{source} could not be downloaded. Try again in a moment"
        raise OwnModelError(own.error)


def _download(own: OwnModel, folder: Path) -> None:
    with _client(own.token) as client:
        for file in own.files:
            before = own.done_bytes
            digest = hashlib.sha256()
            with (folder / file.name).open("wb") as target:
                for attempt in range(1, _ATTEMPTS + 1):
                    try:
                        _fetch(client, own, file, target, digest)
                        break
                    except httpx.TransportError:
                        if attempt == _ATTEMPTS:
                            raise
                        # Goes on where the connection broke off
                        own.removed.wait(attempt)
            if own.done_bytes - before != file.size or file.sha256 not in (None, digest.hexdigest()):
                raise OwnModelError(f"{file.name} of {own.spec.source} arrived damaged. Try again")


def _fetch(client: httpx.Client, own: OwnModel, file: _File, target, digest) -> None:
    start = target.tell()
    headers = {"Range": f"bytes={start}-"} if start else {}
    with client.stream("GET", _address(own.spec.source, own.revision, file.name), headers=headers) as answer:
        if answer.status_code in (401, 403):
            raise OwnModelError(_locked(own.spec.source, own.token))
        answer.raise_for_status()
        if start and answer.status_code != 206:
            raise OwnModelError(f"{file.name} of {own.spec.source} could not be downloaded completely. Try again")
        for chunk in answer.iter_raw(1024 * 1024):
            if own.removed.is_set():
                raise OwnModelError("This model was removed", 404)
            if target.tell() + len(chunk) > file.size:
                raise OwnModelError(f"{file.name} of {own.spec.source} is larger than announced")
            target.write(chunk)
            digest.update(chunk)
            own.done_bytes += len(chunk)


# --- Letting go -----------------------------------------------------------------------------

def put_to_sleep() -> int:
    """Takes models that haven't been used for a while out of the memory."""
    count = 0
    for own in list(_models.values()):
        # A model whose lock is taken is being loaded
        if own.state != "ready" or not own.lock.acquire(blocking=False):
            continue
        try:
            if time.monotonic() - own.last_used > settings.OWN_MODEL_IDLE_SECONDS:
                own.bundle, own.state = None, "asleep"
                count += 1
        finally:
            own.lock.release()
    if count:
        _free_memory()
        logger.info("Took %d unused models of users out of the memory", count)
    return count


def unused() -> list[OwnModel]:
    """Models that haven't been used for a while, whose sessions may have ended."""
    return [own for own in list(_models.values()) if time.monotonic() - own.last_used > settings.OWN_MODEL_IDLE_SECONDS]


def remove_leftovers() -> None:
    """Deletes what a process that was killed during a download left behind."""
    for folder in Path(tempfile.gettempdir()).glob(f"{_FOLDER}*"):
        pid = folder.name.removeprefix(_FOLDER).split("-")[0]
        if not folder.is_dir() or folder.is_symlink() or not pid.isdigit():
            continue
        # In a container the process has the same number after every restart
        if int(pid) == os.getpid() or not _is_running(int(pid)):
            shutil.rmtree(folder, ignore_errors=True)


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def shut_down() -> None:
    """Stops downloads, whose folders are deleted then."""
    with _lock:
        for own in list(_models.values()):
            _forget(own)
