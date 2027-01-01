"""
What the API takes and returns. The TypeScript types of the interface are generated from this:
see "Types of the API" in docs/ARCHITECTURE.md.
"""
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, SecretStr

Task = Literal["transcription", "emotion"]
Seconds = tuple[float, float]  # start and end in the clip


class WithDefaults(BaseModel):
    """For answers with optional parts: they are always there, if only as null, and described as such."""
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


# --- Requests ---

class AudioRequest(BaseModel):
    """A model and the audio it is asked about: an upload, or a file of a dataset."""
    model: str
    file_path: Optional[str] = None
    dataset: Optional[str] = None
    dataset_file: Optional[str] = None


class HeadRequest(AudioRequest):
    layer: Optional[int] = Field(None, description="The middle layer unless given")
    head: int = 0


class DetailedEmotionRequest(AudioRequest):
    model: str = "wav2vec2"
    include_attention: bool = True


class SaliencyRequest(AudioRequest):
    method: Optional[str] = Field(None, description="The first one the model offers unless given")
    word_index: Optional[int] = Field(None, description="Whisper: explain one word instead of the whole transcript")
    no_cache: bool = Field(False, description="Compute it again even if it is known")


class RobustnessRequest(AudioRequest):
    kind: Literal["noise", "pitch", "speed"]


class FilesRequest(BaseModel):
    """Files of a dataset, or uploads if there is no dataset."""
    filenames: list[str]
    dataset: Optional[str] = None


class TranscriptBatchRequest(FilesRequest):
    model: str = "whisper-base"


class EmotionBatchRequest(FilesRequest):
    model: str = "wav2vec2"


class StoredPredictionsRequest(BaseModel):
    model: str
    dataset: str
    files: list[str] = []


class EmbeddingsRequest(BaseModel):
    model: str
    dataset: str
    files: list[str] = Field(min_length=1)
    reduction_method: Optional[str] = Field("pca", description="pca, tsne or umap; null for none")
    n_components: int = Field(3, ge=1, le=3)
    include_vectors: bool = False


class Perturbation(BaseModel):
    type: str
    params: dict[str, Any] = {}


class PerturbRequest(BaseModel):
    file_path: str
    perturbations: list[Perturbation]
    dataset: Optional[str] = None


class JobRequest(BaseModel):
    kind: Literal["predictions", "embeddings", "layers", "voices", "audio-features"]
    model: str
    dataset: str
    files: list[str] = Field(min_length=1)


# --- Models and predictions ---

class ModelInfo(BaseModel):
    id: str
    label: str
    task: Task
    source: str
    built_in: bool
    own: bool = Field(description="Added by this session, which is the only one that can use it")


class OwnModelRequest(BaseModel):
    source: str = Field(max_length=500, description="Hugging Face repository as owner/name, or the link to its page")
    token: Optional[SecretStr] = Field(None, description="For a private repository. Only kept in memory")


class OwnModelStatus(BaseModel):
    id: str
    label: str
    task: Task
    source: str
    revision: str
    state: Literal["loading", "ready", "asleep", "failed"] = Field(
        description="asleep: not in memory after a while without use; it is downloaded again when it is needed")
    done_bytes: int
    total_bytes: int
    error: Optional[str]
    labels: Optional[list[str]] = Field(description="What an emotion model can answer")


class OwnModels(BaseModel):
    offered: bool
    max_mb: int
    idle_minutes: int
    model: Optional[OwnModelStatus]


class DatasetSummary(BaseModel):
    id: str
    label: str
    about: str
    emotions: bool = Field(description="Labelled with emotions; otherwise it is for speech recognition")
    language: str = Field(description="Language code, such as en")
    license: str
    url: str
    files: int
    trained_on: list[str] = Field(description="Models that were trained on it, so their results on it are too good")


class Word(BaseModel):
    text: str
    timestamp: Seconds


class DiffStep(BaseModel):
    kind: Literal["equal", "wrong", "missing", "extra"]
    reference: Optional[str]
    predicted: Optional[str]


class TranscriptPrediction(BaseModel):
    """The measures are null when there is no reference transcript to compare with."""
    predicted_transcript: str
    ground_truth: str
    accuracy_percentage: Optional[float]
    word_error_rate: Optional[float]
    character_error_rate: Optional[float]
    levenshtein_distance: Optional[int]
    exact_match: Optional[float]
    character_similarity: Optional[float]
    word_count_predicted: int
    word_count_truth: int
    wrong_words: Optional[int]
    missing_words: Optional[int]
    extra_words: Optional[int]
    diff: Optional[list[DiffStep]] = Field(description="Word by word comparison with the reference")


class EmotionPrediction(BaseModel):
    predicted_emotion: str
    probabilities: dict[str, float]
    confidence: float
    attention: Optional[list] = Field(description="Per layer and head; only if asked for")
    ground_truth_emotion: Optional[str] = Field(description="The dataset's own label")
    ground_truth_known_to_model: Optional[bool] = Field(
        description='False for labels the model has no class for, such as "calm"')
    is_correct: Optional[bool]
    dataset_in_training: bool = Field(description="The model was trained on this dataset")
    calibrated: bool = Field(description="Probabilities match how often the model is right on new speech")


class StoredPredictions(BaseModel):
    cached_results: dict[str, str]
    missing_files: list[str]
    cache_hit_rate: float


# --- Analyses of a selection of files ---

class Term(BaseModel):
    term: str
    count: int
    percentage: float


class Transcript(BaseModel):
    filename: str
    transcript: str
    word_count: int


class TranscriptBatchSummary(BaseModel):
    total_files: int
    total_words: int
    unique_words: int
    avg_words_per_file: float


class TranscriptBatch(BaseModel):
    common_terms: list[Term]
    individual_transcripts: list[Transcript]
    summary: TranscriptBatchSummary


class FileEmotion(BaseModel):
    filename: str
    predicted_emotion: str
    probabilities: dict[str, float]
    confidence: float


class EmotionBatchSummary(BaseModel):
    total_files: int
    dominant_emotion: str
    dominant_count: int
    dominant_percentage: float


class EmotionBatch(BaseModel):
    emotion_distribution: dict[str, float] = Field(description="Share of the files predicted as each emotion")
    emotion_counts: dict[str, int]
    individual_predictions: list[FileEmotion]
    summary: EmotionBatchSummary


class FileFeatures(BaseModel):
    filename: str
    features: dict[str, float]


class FeatureStatistics(BaseModel):
    mean: float
    std: float
    min: float
    max: float
    median: float


class FeatureDistribution(BaseModel):
    histogram: list[int]
    bins: list[float]


class CommonFeature(BaseModel):
    feature: str
    normalized_mean: float
    stability_score: float
    prevalence_score: float
    mean: float
    std: float


class AudioFeaturesSummary(BaseModel):
    total_files: int
    total_features_extracted: int
    avg_duration: float
    avg_tempo: float


class AudioFeaturesBatch(BaseModel):
    model_context: str
    individual_analyses: list[FileFeatures]
    aggregate_statistics: dict[str, FeatureStatistics]
    feature_distributions: dict[str, FeatureDistribution]
    most_common_features: list[CommonFeature]
    feature_categories: dict[str, list[str]]
    summary: AudioFeaturesSummary


# --- Embeddings ---

class FileEmbedding(BaseModel):
    filename: str
    embedding_dim: int
    embedding: Optional[list[float]] = Field(description="Only with include_vectors")


class EmbeddingPoint(BaseModel):
    filename: str
    coordinates: list[float]


class Embeddings(BaseModel):
    model: str
    dataset: str
    reduction_method: Optional[str]
    n_components: int
    length_removed: bool = Field(description="Differences explained by clip length were taken out before reducing")
    embeddings: list[FileEmbedding]
    reduced_embeddings: Optional[list[EmbeddingPoint]]
    total_files: int
    original_dimension: int


class SingleEmbedding(BaseModel):
    model: str
    file_path: str
    embedding: list[float]
    embedding_dim: int


# --- Attention ---

class TranscriptWords(BaseModel):
    text: str
    words: list[Word]
    total_duration: float
    analysed_duration: float


class AttentionPair(BaseModel):
    from_word: str
    to_word: str
    from_time: Seconds
    to_time: Seconds
    attention_weight: float
    from_index: int
    to_index: int


class AttentionMoment(BaseModel):
    time: float
    attention: float


class WhisperAttention(BaseModel):
    model: str
    layer: int
    head: int
    layers: int = Field(description="Size of the model's decoder")
    heads: int
    text: str
    attention_pairs: list[AttentionPair]
    start_token_attention: list[float] = Field(
        description="Per word, the share of its attention that goes to the start tokens instead of to words")
    timestamp_attention: list[AttentionMoment] = Field(description="Where in the audio the head listens")
    attention_in_clip: float = Field(description="Share of the attention that falls inside the clip, not on padding")
    total_duration: float
    analysed_duration: float = Field(description="Less than total_duration when the clip is longer than Whisper's 30 s window")
    sequence_length: int
    word_chunks: list[Word]


class EmotionAttention(BaseModel):
    model: str
    layer: int
    head: int
    layers: int
    heads: int
    times: list[float] = Field(description="Edges of the moments, in seconds: one more than there are moments")
    matrix: list[list[float]] = Field(
        description="Rows: the moment that attends; columns: the moment attended to. Rows add up to 1")
    received: list[float] = Field(description="Average share of the attention that each moment gets")
    total_duration: float
    analysed_duration: float


# --- Saliency ---

class SaliencySegment(WithDefaults):
    start_time: float
    end_time: float
    saliency: float = Field(description="Below 0: works against the output")
    intensity: float = Field(description="0 to 1, relative to the strongest segment")
    word: Optional[str] = None


class Saliency(WithDefaults):
    model: str
    method: str
    segments: list[SaliencySegment]
    total_duration: float
    analysed_duration: float = Field(description="Less than total_duration when the clip is too long to explain whole")
    target: str = Field(description='What the scores explain, e.g. "the transcript"')
    emotion: Optional[str] = None
    words: Optional[list[Word]] = Field(None, description="Whisper's transcript, to choose word_index from")
    word_index: Optional[int] = None
    series: Optional[list[float]] = None


class ExplanationCheck(BaseModel):
    model: str
    method: str
    word_index: Optional[int]
    removed: list[float] = Field(description="Shares of the clip that were silenced")
    important: list[float]
    random: list[float]
    random_low: list[float]
    random_high: list[float]
    shown_at: float
    important_drop: float
    random_drop: float
    verdict: Literal["holds", "weak", "fails", "unclear"]
    top_slices: list[int]
    slice_seconds: float
    target: str
    before: str
    after: str


# --- Results on a dataset, robustness ---

class TranscriptResult(BaseModel):
    filename: str
    reference: str
    predicted: str
    word_error_rate: float
    words: int
    wrong_words: int
    missing_words: int
    extra_words: int


class EmotionResult(BaseModel):
    filename: str
    reference: str = Field(description="The dataset's label, under the model's name for it")
    predicted: str
    correct: bool
    confidence: float
    label_probability: float


class ClassResult(BaseModel):
    label: str
    files: int
    recall: Optional[float]
    precision: Optional[float]


class ProbeRequest(BaseModel):
    model: str
    dataset: str
    files: list[str] = Field(min_length=1, max_length=2000)


class LayerScore(BaseModel):
    score: float
    low: float = Field(description="With high, the range that 95% of similar samples of speakers fall in")
    high: float


class ProbedProperty(BaseModel):
    """
    `score` is the share of right answers, averaged over the values, or for numbers the share of
    their variance that is explained, which is negative if the guesses are worse than the average.
    """
    name: str
    values: Optional[list[str]] = Field(description="The values to choose between; null for a number")
    left_out: list[str] = Field(description="Values with too few clips or speakers")
    files: int
    speakers: Optional[int]
    new_speakers: bool = Field(description="Tested on speakers that the classifier hasn't heard")
    guessing: float = Field(description="Score of a guess")
    chance: float = Field(description="Score that the best layer reaches with shuffled labels in 5% of cases")
    from_sound: Optional[float] = Field(description="Score from length, loudness and pitch alone")
    layers: list[LayerScore] = Field(description="First what goes into layer 1, then what each layer gives out")


class Probe(BaseModel):
    model: str
    dataset: str
    files: int
    speakers: Optional[int]
    layer_count: int
    properties: list[ProbedProperty]


class ClipReference(BaseModel):
    """A clip of a dataset (`dataset` and `dataset_file`), or an upload (`file_path`)"""
    file_path: Optional[str] = None
    dataset: Optional[str] = None
    dataset_file: Optional[str] = None


class VoiceComparisonRequest(BaseModel):
    first: ClipReference
    second: ClipReference


class VoiceComparison(BaseModel):
    alike: float = Field(description="How alike the voices are, from -1 to 1. About 0.1 for two people")
    probability: float = Field(description="That it is the same person, if both were equally likely beforehand")
    verdict: Literal["same", "different", "unclear"] = Field(description="Unclear between 10% and 90%")
    seconds: list[float] = Field(description="Of speech in the two clips")


class VoiceSearchRequest(BaseModel):
    clip: ClipReference
    dataset: str
    files: list[str] = Field(min_length=1, max_length=20000)
    count: int = Field(20, ge=1, le=200)


class VoiceMatch(BaseModel):
    filename: str
    alike: float
    probability: float
    speaker: Optional[str] = Field(description="As the dataset names them")
    is_same: Optional[bool] = Field(description="Whether that is who speaks in the clip; null if the dataset doesn't say")


class VoiceSearch(BaseModel):
    searched: int
    seconds: float = Field(description="Of speech in the clip")
    speaker: Optional[str] = Field(description="Who speaks in the clip, if the dataset says so")
    same_searched: Optional[int] = Field(description="How many of the searched clips are of the same person")
    matches: list[VoiceMatch] = Field(description="The most alike first")


class VoiceAccuracyRequest(BaseModel):
    dataset: str
    files: list[str] = Field(min_length=1, max_length=2000)


class VoiceRate(BaseModel):
    value: float
    low: float = Field(description="With high, the range that 95% of similar samples of people fall in")
    high: float


class VoiceRates(BaseModel):
    speakers: int = Field(description="People with several clips")
    same: VoiceRate = Field(description="Share of pairs of clips of the same person that are recognised as such")
    different: VoiceRate = Field(description="Share of pairs of different people that are told apart")
    right: VoiceRate = Field(description="Average of the two; guessing gives 0.5")


class VoiceGroup(VoiceRates):
    name: str


class VoiceGroups(BaseModel):
    column: str
    groups: list[VoiceGroup] = Field(description="Both clips are of the group")
    across: Optional[VoiceRates] = Field(description="The two clips are of different groups, for instance one calm and one angry")


class VoiceScores(BaseModel):
    edges: list[float]
    same: list[float] = Field(description="Share of the pairs of the same person between two edges")
    different: list[float]


class VoiceAccuracy(BaseModel):
    dataset: str
    files: int
    speakers: int
    overall: VoiceRates
    nearest: float = Field(description="How often the most alike other clip is of the same person")
    scores: VoiceScores
    grouped: list[VoiceGroups]


class GroupResult(BaseModel):
    name: str
    files: int
    speakers: Optional[int] = Field(description="Null if the dataset doesn't name them, or the groups are the speakers")
    error_rate: float = Field(description="Word error rate with at most as many errors as words per file, or share of wrong emotions")
    low: Optional[float] = Field(description="Range that holds the rate for more people like these with 95% confidence; "
                                             "null for a single speaker")
    high: Optional[float]
    verdict: Literal["worse", "better", "unclear", "too_few"] = Field(description="Compared with all other files")


class GroupedResults(BaseModel):
    column: str = Field(description="Column of the dataset that the files are split by")
    groups: list[GroupResult]
    error_rate: float = Field(description="Of all groups together")
    members: list[int] = Field(description="Group of each entry of `files`; -1 if the dataset doesn't give it")


class EvaluationBase(BaseModel):
    model: str
    dataset: str
    dataset_in_training: bool
    total_files: int
    labelled_files: int = Field(description="Files that have a reference to compare with")
    predicted_files: int = Field(description="Those of them that the model has already predicted")
    grouped: list[GroupedResults] = Field(description="Results by gender, accent, speaker, ..., as far as the dataset has them")


class TranscriptScores(BaseModel):
    word_error_rate: float
    median_word_error_rate: float
    exact_match_rate: float
    words: int
    wrong_words: int
    missing_words: int
    extra_words: int


class EmotionScores(BaseModel):
    accuracy: float
    balanced_accuracy: float
    mean_confidence: float
    most_common_share: float
    labels: list[str]
    confusion: list[list[int]] = Field(description="Files per label (rows) and prediction (columns)")
    per_class: list[ClassResult]


class TranscriptEvaluation(EvaluationBase):
    task: Literal["transcription"]
    scores: Optional[TranscriptScores] = Field(description="Null until a file with a reference is predicted")
    files: list[TranscriptResult]


class EmotionEvaluation(EvaluationBase):
    task: Literal["emotion"]
    unknown_labels: int = Field(description="Files whose label the model has no class for")
    scores: Optional[EmotionScores] = Field(description="Null until a file with a reference is predicted")
    files: list[EmotionResult]


Evaluation = Annotated[Union[TranscriptEvaluation, EmotionEvaluation], Field(discriminator="task")]


class RobustnessPoint(WithDefaults):
    level: Optional[float] = Field(description="Null is the unchanged clip")
    prediction: str
    errors: Optional[int] = None
    words: Optional[int] = None
    word_error_rate: Optional[float] = None
    correct: Optional[bool] = None
    probability: Optional[float] = None


class Robustness(BaseModel):
    model: str
    kind: Literal["noise", "pitch", "speed"]
    reference: str
    reference_is_label: bool = Field(
        description="False when the clip has no label, so its own prediction for the unchanged clip is the reference")
    points: list[RobustnessPoint]


# --- Files ---

class UploadResult(BaseModel):
    message: str
    filename: str
    file_path: str
    file_id: str
    duration: float
    sample_rate: int
    size: int
    prediction: Optional[str] = Field(description="Null if the model failed on it")


class AppliedPerturbation(WithDefaults):
    type: str
    params: dict[str, Any]
    status: str
    error: Optional[str] = None


class PerturbResult(WithDefaults):
    perturbed_file: str
    filename: str
    duration_ms: int
    sample_rate: int
    applied_perturbations: list[AppliedPerturbation]
    success: bool
    error: Optional[str] = None


class DatasetFile(BaseModel):
    filename: str
    original_filename: str
    duration: float
    sample_rate: int
    size: int
    uploaded_at: str
    labels: dict[str, str]


class DatasetInfo(BaseModel):
    """A dataset of the session."""
    dataset_name: str
    formatted_name: str = Field(description="What other requests call it: custom:<name>")
    created_at: str
    files: list[DatasetFile]
    total_files: int


class DatasetList(BaseModel):
    datasets: list[DatasetInfo]
    total_datasets: int


class DatasetCreated(BaseModel):
    message: str
    dataset_name: str
    original_name: str
    metadata: DatasetInfo


class DatasetUpload(BaseModel):
    message: str
    dataset_name: str
    uploaded_files: list[DatasetFile]
    total_files: int
    dataset_metadata: Optional[DatasetInfo]
    errors: list[str]


class DatasetFiles(BaseModel):
    dataset_name: str
    original_name: str
    files: list[DatasetFile]
    total_files: int


class LabelResult(BaseModel):
    labelled_files: int
    total_files: int
    columns: list[str]
    unlabelled: list[str] = Field(description="Files that got no label (the first 20)")
    unmatched_rows: list[str] = Field(description="Names in the CSV that no file of the dataset has (the first 20)")


class DatasetDeleted(BaseModel):
    message: str
    dataset_name: str


# --- Jobs ---

class JobOutcome(BaseModel):
    filename: str
    prediction: Optional[str] = Field(description="Only for predictions")
    error: Optional[str]


class JobStatus(BaseModel):
    id: str
    kind: Literal["predictions", "embeddings", "layers", "voices", "audio-features"]
    model: str
    dataset: str
    state: Literal["running", "paused", "done", "cancelled"]
    total: int
    done: int = Field(description="Files that are finished, including the failed ones")
    failed: int
    outcomes: list[JobOutcome] = Field(description="The finished files, without the first `after`")


# --- The assistant ---

class AssistantStatus(BaseModel):
    offered: bool
    ready: bool = Field(description="Its language model is loaded and answers")
    model: str


class AssistantMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=20_000)
    sources: list[Annotated[str, Field(max_length=300)]] = Field([], max_length=20, description="Of an answer: titles of what was looked up for it")


class AssistantAttachment(BaseModel):
    """
    The chart or result of ECHO that a question is about. `result`: the server looks it up again, with a tool and
    its arguments. `chart`: the numbers behind something that only the page has.
    """
    kind: Literal["result", "chart"]
    name: str = Field(min_length=1, max_length=200)
    tool: Optional[str] = None
    arguments: dict[str, Any] = {}
    uploads: dict[str, str] = Field({}, max_length=2, description="Paths of the uploaded clips among the arguments, by name")
    note: str = Field("", max_length=500, description="Of a chart: where in ECHO it was, with which model and dataset")
    about: str = Field("", max_length=4_000, description="Of a chart: how to read it, and what it comes to")
    content: str = Field("", max_length=2_000_000, description="Of a chart: its numbers as CSV")


class AssistantView(BaseModel):
    """What the person has on screen"""
    model: Optional[str] = None
    dataset: Optional[str] = None
    tab: Optional[str] = None
    file: Optional[str] = Field(None, description="Name of the selected clip")
    file_path: Optional[str] = Field(None, description="Only for uploads")


class AssistantQuestion(BaseModel):
    messages: list[AssistantMessage] = Field(min_length=1, max_length=100, description="The conversation; the question comes last")
    attachments: list[AssistantAttachment] = Field([], max_length=8)
    view: AssistantView = AssistantView()
