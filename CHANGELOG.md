# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security
- An uploaded recording could be downloaded by anyone who knew its random name; now only by the session that uploaded it

### Added
- `deploy/`: ECHO as services that start with the computer, in a sandbox and behind a Cloudflare tunnel, without Docker ([#95](https://github.com/AnasSAV/ECHO/issues/95))
- An assistant in a resizable chat window that answers questions about results, charts and clips, with its sources. Any chart or result of the page can be added to a question, with the numbers behind it ([#98](https://github.com/AnasSAV/ECHO/issues/98)). It looks things up in ECHO and runs on a language model of your own; off unless `ASSISTANT_URL` is set
- Limits per visitor on requests, work at once, uploads, jobs and own models, and limits on the length of recordings, all uploads together and the memory of the GPU; all off by default

### Changed
- Files of a custom dataset are uploaded in batches, so large ones get past proxies that limit the size of a request
- Time stretch is limited to a factor of 4
- The cards of the tour were darkened together with the page behind them
- The page says so when the server isn't answering or a file is too large for it

## [2.0.0] - 2026-12-24

### Security
- Names of files, datasets and sessions could point outside their folders, so anyone who could reach the API could read, write or delete files on the server ([#52](https://github.com/AnasSAV/ECHO/issues/52), [#56](https://github.com/AnasSAV/ECHO/issues/56))
- Uploads and custom datasets could be listed, read and deleted by other sessions, and stored predictions could be replaced with false ones
- Session cookies were written to the logs, and `/debug/session` showed the headers of a request; it is now off unless `ENABLE_DEBUG_ROUTES` is set
- Uploads have a size limit, and other sites can't read answers unless they are in `ALLOWED_ORIGINS`

### Added
- Docker images for the frontend and backend, and `compose.yml` to run the whole application (`compose.gpu.yml` for NVIDIA GPUs)
- CI on every pull request: backend tests, frontend lint, type check, tests and build, and a Docker smoke test
- `start-dev.sh`, which starts Redis, the backend and the frontend for development
- Settings `WHISPER_LANGUAGE`, `PRELOAD_MODELS`, `UPLOAD_SWEEP_INTERVAL_SECONDS` and `LOG_LEVEL`
- Uploads of expired sessions are deleted periodically
- Saliency can explain a single word of a Whisper transcript, and has Integrated Gradients as a method of its own
- Emotion predictions show the dataset's label and whether the prediction matches it
- Settings `EMOTION_TEMPERATURE` and `MAX_SALIENCY_SECONDS` (`MAX_SALIENCY_SECONDS_SHAP` and `SALIENCY_SHAP_SAMPLES` are gone)
- The embedding plot can be coloured by emotion, prediction, duration and other columns, with a legend that isolates a group
- The file table sorts by any column, and jumps to the page of a file picked in the plot
- Whisper Large v3 can be chosen in the model menu
- CREMA-D as a built-in dataset: 144 clips of acted emotions that the emotion model wasn't trained on
- Whisper transcripts of RAVDESS and CREMA-D are listed next to the sentence that was spoken
- Results of a model on a whole dataset: word error rate or accuracy, confusion matrix, worst files first, CSV export and a report page to save as a PDF
- Two models side by side, on one file and on a dataset
- Robustness curves for noise, pitch and speed, for one file or a sample of the dataset
- A check of whether a saliency explanation holds, by silencing what it calls important
- Transcripts are compared with the reference word by word
- Clicking a word of a transcript plays it, explains it and marks its row in the attention matrix
- Attention of emotion models
- Recording with the microphone, and frequency masking as a perturbation
- Labels for custom datasets, from a CSV file
- `EXTRA_MODELS` adds Whisper and emotion models from Hugging Face
- Links that describe what is on screen, and saved views
- The file table shows which predictions are wrong and can list only those; the plot can be coloured by result
- Charts, the embedding plot and the file table can be saved as PNG and CSV
- A timeline tab with waveform, spectrogram, words, saliency and attention on one time axis, which plays from where it is clicked
- Dark mode, following the system by default
- A layout for small screens, with one panel at a time
- A tour of the interface on the first visit, and a "How to read this" note on every chart
- Long jobs show how far they are and can be cancelled; predicting a dataset can be paused
- Work on many files is a job of the backend (`/jobs`), which goes on when the page is closed and after a restart of the backend
- Results, custom datasets and jobs are stored in an SQLite database, so they survive a restart; settings `DATABASE_PATH` and `MAX_RESULTS_MB`
- The API is described in `Backend/openapi.json`, from which the types of the interface are generated
- 24 complete datasets with about 63,000 clips in 11 languages can be downloaded with `scripts/get_datasets.py`: 15 of emotional speech and 9 for speech recognition. The dataset menu lists those that are there, with their language, size and licence
- WavLM as an emotion model, with a classifier trained on nine datasets in seven languages (`scripts/train_emotion_model.py`)
- On datasets with more than 300 files, a random sample can be predicted instead of everything, and the embedding plot starts with 300 files spread over the dataset
- Results by group: error rates by speaker, gender, accent, age, clip length or any other column of a dataset, with 95% ranges that take speakers into account; also in the report and as CSV. `/evaluation` returns them under `grouped`
- The results say when a few files in which the model repeats itself make up much of the word error rate
- Users can add a model of their own from Hugging Face, public or private. It is only held in memory, only its owner can use it, and it leaves the memory after an hour without use (`/models/own`; settings `OWN_MODELS_AT_ONCE`, `OWN_MODEL_MAX_MB` and `OWN_MODEL_IDLE_SECONDS`)
- Emotion models based on HuBERT or Wav2Vec2 whose classifier averages over time first, a common variant
- A *Layers* tab that shows what a model has learned: how well emotion, speaker, sentence, accent, clip length and other properties can be read from each of its layers, compared with chance and with what length, loudness and pitch alone give away (`/probe`, and jobs of the kind `layers`)
- A *Voices* tab for speaker identification: whether two clips are of the same person, the clips of a dataset with the most similar voices, and how well that works by gender, accent, emotion or clip length (`/voices/compare`, `/voices/search`, `/voices/accuracy`, and jobs of the kind `voices`). Voices of users' own recordings are only held in memory
- `GET /datasets` lists the datasets, and `GET /jobs` the unfinished jobs of a session
- Guides for users, installation, deployment, the architecture, and models and datasets in `docs/`, with a shorter README; forms for issues and pull requests, and `CITATION.cff`
- The ECHO logo as the icon of the page, and in the preview of a link to it

### Changed
- Whisper transcribes in English by default instead of detecting the language of each clip, so some transcripts differ from before; set `WHISPER_LANGUAGE` to empty for the old behaviour
- Models are loaded on first use instead of at startup
- Production builds of the frontend call `/api` on their own origin; set `VITE_API_BASE_URL` for a backend elsewhere (the default used to be `http://localhost:8000`)
- Updated to FastAPI 0.115+, Starlette 1, NumPy 2, httpx 0.28+ and pytest 9; Python 3.13 is supported
- `inferences.py` is split into one module per feature; the API itself is unchanged
- The frontend's API data is fully typed
- Attention for a clip is computed once and kept, so changing layer or head no longer runs the model again; saliency is reused until "Compute again" is clicked
- `/inferences/embeddings` leaves out the full vectors unless `include_vectors` is set, which makes the response about 50 times smaller
- Updated to Vite 8, Vitest 5, Plotly 4 and React Router 7, which clears all `npm audit` findings
- Emotion percentages are calibrated: on CREMA-D, which the model wasn't trained on, it was right 47% of the time while reporting 94% confidence. The predicted emotions don't change
- Noise is set as a signal-to-noise ratio in dB (`snr_db`) instead of a fixed level, so it affects quiet and loud clips alike; the API still accepts `noise_level`
- Word error rate normalises text as Whisper's own evaluation does, is no longer capped at 1, and accuracy is 1 - WER
- Whisper's saliency method `gradcam` is replaced by `gradient`: Grad-CAM was no better than chance on it. It remains for the emotion model
- `/inferences/wav2vec2-batch` and `/inferences/whisper-batch` no longer return `cache_info`
- A prediction or perturbation that fails returns an error status instead of a result
- Analyses of a selection cover all of its files instead of the first 50; the API accepts many files per request
- Text in the interface is at least 12 px, and the header says ECHO
- Each model works in a thread of its own and does what someone waits for before work on whole datasets. Identical requests are computed once, and work nobody waits for any more is dropped
- Redis is only used for sessions and results that the interface stores itself
- `/queue`, which only recorded work and never did any, is removed
- Missing or invalid fields of a request are answered with status 422 instead of 400
- `/evaluation` returns its figures under `scores`, which is null until a file is scored; values that are unknown are null instead of left out
- Everything can be reached by keyboard and has a name for screen readers, and no information depends on colour alone
- Whisper transcribes each dataset in its own language; `WHISPER_LANGUAGE` is for uploads and your own datasets
- `EMOTION_TEMPERATURE` has no default any more: each emotion model has a value of its own, which the setting replaces
- Requests for many files accept up to 20,000
- With a GPU, the models use at most 4 threads of the processor unless `OMP_NUM_THREADS` is set, which makes them several times faster when more than one thing runs on a computer with many cores

### Fixed
- Whisper saliency was misplaced in time, and explained how active the encoder was instead of the transcript
- Saliency methods were mislabelled ("GradCAM" was Integrated Gradients), and failures were replaced by a loudness-like map
- Attention between words used the wrong tokens for 44% of words, and repeated words were merged in the matrix
- The attention timeline assumed evenly spaced words; it now shows where in the audio the head listens
- The Whisper embedding plot mostly showed how long the clips were
- Whisper accuracy failed with a server error for files from custom datasets
- Selecting a file sent every prediction request twice, and a slow answer could replace the result of a newer selection
- Uploading a file broke batch inference and reloading for the open dataset
- Uploaded files and perturbed copies were missing from the table
- The search box above the table had no effect
- Reloading a custom dataset emptied the table
- The sample rate of dataset files was always shown as 8 kHz
- The Upload button in the header and the player's back and forward buttons did nothing
- Audio files can be dropped anywhere on the page
- The attention panel offered layers and heads the model doesn't have, and showed layer 0 for them
- Results of Wav2Vec2 on TESS are marked as too good: it was trained on that dataset as well
- Words in Tamil, Hindi and Bengali were broken into letters when transcripts were compared
- An ellipsis in an English transcript counted as a wrong word
- After a reload, the page shows a job that is still running
- Models from `EXTRA_MODELS` whose weights lack the classifier are refused; they used to answer at random
- Fine-tuned Whisper models without language settings can be used
- Changing the plot while its embeddings were being computed could stop with "The job was cancelled in another window"
- Passages of EdAcc that are marked as not to be scored are left out, and very long transcripts are shortened in the list of files

## [1.0.0] - 2025-10-13

### Added
- **Initial stable release of LIT for Voice** - A comprehensive Learning Interpretability Tool for Audio Models
- **Frontend Application** (React 18 + TypeScript + Vite)
  - Interactive audio waveform visualization with playback controls
  - Model prediction analysis dashboard
  - Attention pattern visualization for transformer-based audio models
  - High-dimensional audio embedding visualization in 2D/3D space
  - Gradient-based saliency mapping for audio inputs
  - Comprehensive perturbation tools for model robustness testing
  - Responsive UI built with Tailwind CSS and shadcn/ui components
  - Audio file upload and management system
  
- **Backend API** (FastAPI + Python 3.11)
  - RESTful API for audio processing and model inference
  - Support for transformer-based audio models (Whisper, Wav2Vec2)
  - Redis caching for predictions and analysis results
  - Audio perturbation service with various transformation techniques
  - Custom dataset handling and management
  - Session-based file management
  - Comprehensive test suite with pytest
  
- **Core Features**
  - Audio data management with metadata support
  - Interactive waveform viewer with zoom and navigation
  - Model prediction analysis with confidence scores
  - Attention mechanism visualization
  - Embedding space exploration tools
  - Saliency map generation for interpretability
  - Multiple audio perturbation techniques
  - Real-time model inference and analysis
  
- **Infrastructure**
  - Docker Compose setup for Redis
  - Comprehensive development environment setup
  - CI/CD ready project structure
  - Detailed documentation and setup guides
  
- **Documentation**
  - Comprehensive README with installation instructions
  - Contributing guidelines for developers
  - Code of conduct for community participation
  - Security policy for responsible disclosure
  - Project structure documentation
  
### Technical Stack
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, shadcn/ui, TanStack Query
- **Backend**: FastAPI, Python 3.11, Redis, PyTorch, Transformers, Librosa
- **Audio Processing**: Web Audio API, Librosa, SoundFile
- **Visualization**: Custom React components, Chart.js integration
- **Development**: ESLint, Prettier, pytest, Docker

### Supported Models
- OpenAI Whisper (speech recognition)
- Facebook Wav2Vec2 (speech representation learning)
- Custom transformer-based audio models

### Sample Datasets
- Common Voice validation subset
- RAVDESS emotion recognition subset
- Support for custom audio dataset uploads

---

**Full Changelog**: https://github.com/AnasSAV/LIT-for-Voice/commits/v1.0.0