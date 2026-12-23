"""Whisper transcripts: batch term analysis and accuracy against ground truth."""
import logging

from fastapi import APIRouter, HTTPException, Request

from app.api.common import audio_path_or_404, get_session_id, model_or_400
from app.api.routes.inferences import cached_prediction
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.services.dataset_service import resolve_file
from app.services.ground_truth import ground_truth
from app.services.metrics import align_transcript, transcript_metrics
from app.services.model_registry import TRANSCRIPTION

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/inferences/whisper-batch")
async def batch_whisper_analysis(request: Request):
    """
    Get batch whisper transcripts from cache and analyze common terms
    """
    try:
        body = await request.json()
        filenames = body.get("filenames", [])
        model = body.get("model", "whisper-base")
        dataset = body.get("dataset")
        
        logger.info(f"batch_whisper_analysis called with: filenames={len(filenames)} files, dataset={dataset}, model={model}")
        
        if not filenames:
            raise HTTPException(status_code=400, detail="No filenames provided")
        
        if len(filenames) > 50:  # Limit batch size
            raise HTTPException(status_code=400, detail="Too many files. Maximum 50 files per batch.")
        
        model_or_400(model, TRANSCRIPTION)

        # Process each file - try to get from cache first
        individual_transcripts = []
        all_words = []
        missing_count = 0
        
        session_id = get_session_id(request)
        
        for filename in filenames:
            try:
                # Get file path and create cache key
                if dataset:
                    file_path = resolve_file(dataset, filename, session_id)
                else:
                    try:
                        # Only files directly inside uploads/ (no absolute paths or ../)
                        file_path = resolve_upload_path(str(UPLOAD_DIR / str(filename)))
                    except FileNotFoundError:
                        logger.warning("Upload not found: %s", filename)
                        missing_count += 1
                        continue
                
                transcript = (await cached_prediction(model, file_path))["prediction"]

                if transcript:
                    # Clean and tokenize transcript
                    words = transcript.lower().split()
                    # Remove common stop words and punctuation
                    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them'}
                    filtered_words = [word.strip('.,!?";:()[]{}').lower() for word in words if word.strip('.,!?";:()[]{}').lower() not in stop_words and len(word.strip('.,!?";:()[]{}')) > 2]
                    
                    individual_transcripts.append({
                        "filename": filename,
                        "transcript": transcript,
                        "word_count": len(words)
                    })
                    
                    all_words.extend(filtered_words)
                    
            except Exception:
                logger.exception(f"Error processing {filename}")
                missing_count += 1
                continue
        
        logger.info(f"Transcribed {len(individual_transcripts)} files out of {len(filenames)} (failed: {missing_count})")
        if not individual_transcripts:
            raise HTTPException(status_code=404, detail=f"Could not process any of the selected files. Failed to generate transcripts for {missing_count} files.")
        
        # Calculate word frequency
        from collections import Counter
        word_counts = Counter(all_words)
        total_words = len(all_words)
        
        # Get top terms with percentages
        common_terms = []
        for word, count in word_counts.most_common(10):  # Get top 10, frontend will show top 5
            percentage = (count / total_words) * 100
            common_terms.append({
                "term": word,
                "count": count,
                "percentage": percentage
            })
        
        return {
            "common_terms": common_terms,
            "individual_transcripts": individual_transcripts,
            "summary": {
                "total_files": len(individual_transcripts),
                "total_words": total_words,
                "unique_words": len(word_counts),
                "avg_words_per_file": sum(t["word_count"] for t in individual_transcripts) / len(individual_transcripts)
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in batch whisper analysis")
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


@router.post("/inferences/whisper-accuracy")
async def get_whisper_accuracy(request: Request):
    """Transcript of a file, compared with the dataset's own when there is one"""
    body = await request.json()
    dataset, dataset_file = body.get("dataset"), body.get("dataset_file")
    model = model_or_400(body.get("model", "whisper-base"), TRANSCRIPTION).id
    path = audio_path_or_404(request, body.get("file_path"), dataset, dataset_file)

    try:
        predicted = (await cached_prediction(model, path))["prediction"]
        truth = ground_truth(dataset, dataset_file, get_session_id(request)).transcript or ""
        return {
            "predicted_transcript": predicted,
            "ground_truth": truth,
            **transcript_metrics(predicted, truth),
            "diff": align_transcript(predicted, truth) if truth else None,
        }
    except Exception as e:
        logger.exception("Error in whisper accuracy calculation")
        raise HTTPException(status_code=500, detail=f"Accuracy calculation failed: {e}")
