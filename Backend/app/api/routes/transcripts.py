"""Whisper transcripts: batch term analysis and accuracy against ground truth."""
import logging
from collections import Counter

from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, batch_file, batch_or_400, failures_as_http, get_session_id, model_or_400
from app.api.schemas import AudioRequest, TranscriptBatch, TranscriptBatchRequest, TranscriptPrediction
from app.services.ground_truth import ground_truth
from app.services.languages import language_of
from app.services.metrics import align_transcript, transcript_metrics
from app.services.model_registry import TRANSCRIPTION
from app.services.predictions import prediction

logger = logging.getLogger(__name__)
router = APIRouter()

STOP_WORDS = frozenset("""
the a an and or but in on at to for of with by is are was were be been being have has had do does did will would
could should may might can this that these those i you he she it we they me him her us them
""".split())
_PUNCTUATION = '.,!?";:()[]{}'


@router.post("/inferences/whisper-batch", response_model=TranscriptBatch)
async def batch_whisper_analysis(http_request: Request, request: TranscriptBatchRequest):
    """Transcripts of several files, and the words that are most common in them"""
    model = model_or_400(http_request, request.model, TRANSCRIPTION).id
    session_id = get_session_id(http_request)
    individual_transcripts = []
    word_counts: Counter = Counter()
    failed = 0
    for filename in batch_or_400(request.filenames):
        try:
            transcript = (await prediction(model, batch_file(request.dataset, filename, session_id)))["prediction"]
        except Exception:
            logger.exception("Could not transcribe a file of the batch")
            failed += 1
            continue
        if transcript:
            words = transcript.lower().split()
            individual_transcripts.append({"filename": filename, "transcript": transcript, "word_count": len(words)})
            stripped = (word.strip(_PUNCTUATION) for word in words)
            word_counts.update(word for word in stripped if word not in STOP_WORDS and len(word) > 2)

    if not individual_transcripts:
        raise HTTPException(status_code=404, detail=f"Could not process any of the selected files. Failed to generate transcripts for {failed} files.")

    total_words = word_counts.total()
    return {
        "common_terms": [{"term": word, "count": count, "percentage": count / total_words * 100}
                         for word, count in word_counts.most_common(10)],
        "individual_transcripts": individual_transcripts,
        "summary": {
            "total_files": len(individual_transcripts),
            "total_words": total_words,
            "unique_words": len(word_counts),
            "avg_words_per_file": sum(t["word_count"] for t in individual_transcripts) / len(individual_transcripts),
        },
    }


@router.post("/inferences/whisper-accuracy", response_model=TranscriptPrediction)
async def get_whisper_accuracy(http_request: Request, request: AudioRequest):
    """Transcript of a file, compared with the dataset's own when there is one"""
    model = model_or_400(http_request, request.model, TRANSCRIPTION).id
    path = audio_path_or_404(http_request, request.file_path, request.dataset, request.dataset_file)
    with failures_as_http("Accuracy calculation failed", value_error=500):
        predicted = (await prediction(model, path))["prediction"]
        truth = ground_truth(request.dataset, request.dataset_file, get_session_id(http_request)).transcript or ""
        language = language_of(path)
        return {
            "predicted_transcript": predicted,
            "ground_truth": truth,
            **transcript_metrics(predicted, truth, language),
            "diff": align_transcript(predicted, truth, language) if truth else None,
        }
