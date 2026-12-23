"""Whisper transcripts: batch term analysis and accuracy against ground truth."""
import difflib
import logging
import re
import string

import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from app.api.common import get_session_id, upload_path_or_404
from app.api.routes.inferences import run_inference
from app.core.cache_keys import file_fingerprint
from app.core.redis import get_result
from app.core.security import UPLOAD_DIR, resolve_upload_path
from app.services.dataset_service import DATA_DIR, resolve_file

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
        
        # Process each file - try to get from cache first
        individual_transcripts = []
        all_words = []
        cached_count = 0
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
                
                # Create cache key (same as used in regular inference)
                file_content_hash = file_fingerprint(file_path)
                cache_key = f"{model}_{file_content_hash}"
                
                # Try to get from cache first
                cached_result = await get_result(model, cache_key)
                
                transcript = None
                if cached_result is not None:
                    # Extract transcript from cached result
                    if isinstance(cached_result, dict):
                        transcript = cached_result.get("prediction", cached_result.get("transcript"))
                    else:
                        transcript = cached_result
                    cached_count += 1
                    logger.info(f"Using cached transcript for {filename}")
                else:
                    # Not in cache - run inference to generate transcript
                    logger.info(f"No cached transcript found for {filename}, running inference...")
                    try:
                        # Run inference to generate transcript
                        inference_result = await run_inference(model, None, dataset, filename, session_id)
                        
                        if inference_result and isinstance(inference_result, dict):
                            transcript = inference_result.get("prediction", inference_result.get("transcript"))
                            if transcript:
                                logger.info(f"Generated and cached transcript for {filename}")
                                # The transcript is automatically cached by run_inference
                            else:
                                logger.warning(f"No transcript in inference result for {filename}")
                                missing_count += 1
                                continue
                        elif isinstance(inference_result, str):
                            transcript = inference_result
                            logger.info(f"Generated transcript for {filename}")
                        else:
                            logger.warning(f"Invalid inference result for {filename}: {type(inference_result)}")
                            missing_count += 1
                            continue
                            
                    except Exception as inference_error:
                        logger.error(f"Failed to run inference for {filename}: {inference_error}")
                        missing_count += 1
                        continue
                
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
        
        logger.info(f"Successfully processed {len(individual_transcripts)} files out of {len(filenames)} (cached: {cached_count}, generated: {len(individual_transcripts) - cached_count}, failed: {missing_count})")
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
            },
            "cache_info": {
                "cached_count": cached_count,
                "missing_count": missing_count,
                "cache_hit_rate": cached_count / len(filenames) if filenames else 0
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in batch whisper analysis")
        raise HTTPException(status_code=500, detail=f"Batch analysis failed: {str(e)}")


@router.post("/inferences/whisper-accuracy")
async def get_whisper_accuracy(request: Request):
    """
    Get whisper prediction from cache and compare with ground truth
    """
    try:
        body = await request.json()
        model = body.get("model", "whisper-base")
        dataset = body.get("dataset")
        dataset_file = body.get("dataset_file")
        file_path = body.get("file_path")
        
        if not dataset_file and not file_path:
            raise HTTPException(status_code=400, detail="Either dataset_file or file_path must be provided")
        
        session_id = get_session_id(request)
        
        # Get file path
        if file_path:
            resolved_path = upload_path_or_404(file_path)
        else:
            try:
                resolved_path = resolve_file(dataset, dataset_file, session_id)
            except (FileNotFoundError, ValueError) as e:
                raise HTTPException(status_code=404, detail=str(e))
        
        if not resolved_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        # Create cache key and get cached prediction
        file_content_hash = file_fingerprint(resolved_path)
        cache_key = f"{model}_{file_content_hash}"
        
        cached_result = await get_result(model, cache_key)
        
        if cached_result is None:
            # If not cached, run inference first
            logger.debug(f"No cached result found, running inference for {dataset_file}")
            try:
                # Run inference to get the prediction and cache it
                if dataset and dataset_file:
                    inference_result = await run_inference(model, None, dataset, dataset_file, session_id)
                else:
                    inference_result = await run_inference(model, str(resolved_path), None, None, session_id)
                
                # Now try to get the cached result again
                cached_result = await get_result(model, cache_key)
                if cached_result is None:
                    # If still not cached, use the inference result directly
                    cached_result = {"prediction": inference_result}
            except Exception as e:
                logger.warning("Failed to run inference for %s", dataset_file, exc_info=True)
                raise HTTPException(status_code=500, detail=f"Failed to run inference for {dataset_file}: {str(e)}")
        
        # Extract transcript from cached result
        if isinstance(cached_result, dict):
            predicted_transcript = cached_result.get("prediction", cached_result.get("transcript", ""))
        else:
            predicted_transcript = str(cached_result)
        
        # Get ground truth from dataset metadata
        ground_truth = ""
        if dataset and dataset_file:
            # Load dataset metadata
            if dataset == "common-voice":
                metadata_path = DATA_DIR / "common_voice_valid_dev" / "common_voice_valid_data_metadata.csv"
            elif dataset == "ravdess":
                metadata_path = DATA_DIR / "ravdess_subset" / "ravdess_subset_metadata.csv"
            elif dataset.startswith("custom:"):
                # For custom datasets, ground truth is not available - skip ground truth extraction
                ground_truth = ""
                metadata_path = None
            else:
                raise HTTPException(status_code=400, detail=f"Unknown dataset: {dataset}")
            
            if metadata_path and metadata_path.exists():
                df = pd.read_csv(metadata_path)
                # Find the row for this file
                # Try both with and without path prefix
                file_rows = df[df['filename'] == dataset_file]
                if file_rows.empty:
                    # Try with path prefix for common-voice
                    if dataset == "common-voice":
                        file_rows = df[df['filename'] == f"cv-valid-dev/{dataset_file}"]
                
                if not file_rows.empty:
                    # Try different column names for transcript/text
                    if dataset == "common-voice":
                        # For common-voice, use 'text' column
                        for col in ['text', 'transcript', 'sentence', 'label']:
                            if col in df.columns:
                                ground_truth = str(file_rows.iloc[0][col])
                                break
                    elif dataset == "ravdess":
                        # For RAVDESS, use 'statement' column
                        for col in ['statement', 'text', 'transcript', 'sentence']:
                            if col in df.columns:
                                ground_truth = str(file_rows.iloc[0][col])
                                break
        
        # If ground truth is not available, we'll return None for metrics but still provide the prediction
        has_ground_truth = bool(ground_truth)
        if not ground_truth:
            logger.debug(f"No ground truth found for dataset: {dataset}, file: {dataset_file}. Continuing without accuracy metrics.")
        
        # Calculate accuracy metrics
        def calculate_accuracy(predicted, ground_truth):
            # Clean and normalize both strings
            def clean_text(text):
                # Convert to lowercase
                text = text.lower()
                # Remove punctuation
                text = text.translate(str.maketrans('', '', string.punctuation))
                # Remove extra whitespace and normalize
                text = re.sub(r'\s+', ' ', text).strip()
                return text
            
            pred_clean = clean_text(predicted)
            truth_clean = clean_text(ground_truth)
            
            # Split into words for word-based metrics
            pred_words = pred_clean.split()
            truth_words = truth_clean.split()
            
            # Character-based similarity (after cleaning)
            char_similarity = difflib.SequenceMatcher(None, pred_clean, truth_clean).ratio()
            
            # Word-based similarity (after cleaning)
            word_similarity = difflib.SequenceMatcher(None, pred_words, truth_words).ratio()
            
            # Exact match accuracy
            exact_match = 1.0 if pred_clean == truth_clean else 0.0
            
            # Levenshtein distance (character-level)
            def levenshtein_distance(s1, s2):
                if len(s1) < len(s2):
                    return levenshtein_distance(s2, s1)
                if len(s2) == 0:
                    return len(s1)
                
                previous_row = list(range(len(s2) + 1))
                for i, c1 in enumerate(s1):
                    current_row = [i + 1]
                    for j, c2 in enumerate(s2):
                        insertions = previous_row[j + 1] + 1
                        deletions = current_row[j] + 1
                        substitutions = previous_row[j] + (c1 != c2)
                        current_row.append(min(insertions, deletions, substitutions))
                    previous_row = current_row
                
                return previous_row[-1]
            
            lev_dist = levenshtein_distance(pred_clean, truth_clean)
            
            # Word Error Rate (WER) - standard ASR metric
            def calculate_wer(predicted_words, reference_words):
                # This is a simplified WER calculation using edit distance on word level
                if len(reference_words) == 0:
                    return 1.0 if len(predicted_words) > 0 else 0.0
                
                # Calculate word-level edit distance
                word_lev_dist = levenshtein_distance(predicted_words, reference_words)
                wer = word_lev_dist / len(reference_words)
                return min(wer, 1.0)  # Cap at 1.0
            
            # Character Error Rate (CER)
            def calculate_cer(predicted_chars, reference_chars):
                if len(reference_chars) == 0:
                    return 1.0 if len(predicted_chars) > 0 else 0.0
                
                char_lev_dist = levenshtein_distance(predicted_chars, reference_chars)
                cer = char_lev_dist / len(reference_chars)
                return min(cer, 1.0)  # Cap at 1.0
            
            wer = calculate_wer(pred_words, truth_words)
            cer = calculate_cer(pred_clean, truth_clean)
            
            # Overall accuracy based on word similarity (most intuitive)
            accuracy_percentage = word_similarity * 100
            
            return {
                "accuracy_percentage": accuracy_percentage,
                "word_error_rate": wer,
                "character_error_rate": cer,
                "levenshtein_distance": lev_dist,
                "exact_match": exact_match,
                "character_similarity": char_similarity * 100,
                "word_count_predicted": len(pred_words),
                "word_count_truth": len(truth_words)
            }
        
        # Calculate accuracy metrics only if ground truth is available
        if has_ground_truth:
            accuracy_metrics = calculate_accuracy(predicted_transcript, ground_truth)
            return {
                "predicted_transcript": predicted_transcript,
                "ground_truth": ground_truth,
                **accuracy_metrics
            }
        else:
            # Return just the prediction without ground truth metrics
            return {
                "predicted_transcript": predicted_transcript,
                "ground_truth": "",
                "accuracy_percentage": None,
                "word_error_rate": None,
                "character_error_rate": None,
                "levenshtein_distance": None,
                "exact_match": None,
                "character_similarity": None,
                "word_count_predicted": len(predicted_transcript.split()) if predicted_transcript else 0,
                "word_count_truth": 0
            }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in whisper accuracy calculation")
        raise HTTPException(status_code=500, detail=f"Accuracy calculation failed: {str(e)}")
