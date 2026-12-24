<p align="center">
  <img width="1920" height="1080" alt="ECHO" src="https://github.com/user-attachments/assets/9db0b7eb-a701-4f25-aa27-ec950762bd57" />
</p>

# ECHO - Explainable Computation for Hearing Outputs

<p align="center">
  <a href="https://github.com/AnasSAV/ECHO">
    <img src="https://img.shields.io/badge/version-v1.0-blue" alt="Version"/>
  </a>
  <a href="https://github.com/AnasSAV/ECHO/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/AnasSAV/ECHO" alt="License"/>
  </a>
  <a href="https://github.com/AnasSAV/ECHO/stargazers">
    <img src="https://img.shields.io/github/stars/AnasSAV/ECHO" alt="Stars"/>
  </a>
  <a href="https://github.com/AnasSAV/ECHO/network/members">
    <img src="https://img.shields.io/github/forks/AnasSAV/ECHO" alt="Forks"/>
  </a>
  <a href="https://github.com/AnasSAV/ECHO/issues">
    <img src="https://img.shields.io/github/issues/AnasSAV/ECHO" alt="Issues"/>
  </a>
</p>

> **Learning Interpretability Tool for Audio Models**

Interpreting how deep learning models make decisions is crucial, especially in high-stakes applications like speech recognition, emotion detection, and speaker identification. While the Learning Interpretability Tool (LIT) enables exploration of text and tabular models, there's a lack of equivalent tools for voice-based models. Voice data poses additional challenges due to its temporal nature and multi-modal representations (e.g., waveform, spectrogram).

ECHO extends the interpretability paradigm to audio models, providing researchers and developers with tools to analyze and debug speech models with greater transparency. Through interactive visualizations, attention mechanisms, and perturbation analyses, you can gain deeper insights into how your audio models make decisions.

## Features

* **Audio Data Management**: Upload and manage audio datasets with metadata
* **Timeline**: Waveform, spectrogram, words, saliency and attention of a clip on one time axis; click to play from there
* **Model Prediction Analysis**: Examine model predictions and confidence scores
* **Attention Visualization**: Explore attention patterns in transformer-based audio models
* **Embedding Analysis**: Visualize high-dimensional audio embeddings in 2D/3D space
* **Saliency Mapping**: Identify the audio a transcript, a single word or an emotion depends on, with gradients, Grad-CAM, Integrated Gradients, GradientSHAP or LIME
* **Explanation Check**: Silence what an explanation calls important and see whether the prediction really depends on it
* **Dataset Results**: Word error rate or accuracy, confusion matrix and the worst files first, also as a CSV file or a PDF report
* **Results by Group**: Whether a model does worse for some speakers, accents, ages or clip lengths, and whether the difference is larger than chance
* **What the Model Has Learned**: From which layers emotion, speaker, sentence, accent, loudness and more can be read
* **Speaker Identification**: Whether two clips are of the same person, which clips have the same voice, and how reliable that is for different groups of people
* **Model Comparison**: Two models side by side, on one file and on a whole dataset
* **Perturbation Tools**: Add noise, mask time or frequencies, and change pitch or speed
* **Robustness Curves**: Follow the prediction as noise, pitch or speed changes step by step
* **Your Own Model**: Try a Whisper or emotion model from Hugging Face; the server only holds it in memory
* **Your Own Data**: Record with the microphone, upload datasets, and add labels to them with a CSV file
* **Shareable Views**: The address of the page always describes what is on screen
* **Made to Be Read**: A tour, a "How to read this" note on every chart, dark mode, keyboard access and a layout for small screens

## Tech Stack

* **Frontend**: React 18 + TypeScript + Vite
* **UI Framework**: Tailwind CSS + shadcn/ui components
* **State Management**: TanStack Query
* **Data Visualization**: Plotly and custom React components
* **Audio Processing**: Web Audio API
* **Backend**: FastAPI + Python 3.11+
* **Models**: Transformer-based audio models (Whisper, WavLM, Wav2Vec2)
* **Storage**: SQLite for results, datasets and jobs; Redis for sessions

## Prerequisites

- **Frontend**:
  - Node.js (v18 or higher)
  - npm or bun package manager

- **Backend**:
  - Python 3.11 or newer
  - Docker (for Redis)

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/AnasSAV/ECHO.git
cd ECHO
```

### 2. Set up the Frontend
```bash
cd Frontend
npm install
npm run dev
```

### 3. Start Redis server in Docker
```bash
# In a new terminal
cd Backend
docker compose up -d
```

### 4. Set up the Backend

#### Using Python venv (recommended)
```bash
cd Backend
python -m venv .venv
.venv\Scripts\activate  # On Windows
source .venv/bin/activate  # On Unix or MacOS
python -m pip install --upgrade pip
# NVIDIA GPU: install the matching CUDA build of PyTorch first, e.g. for CUDA 13
# (also covers ARM64 machines such as DGX Spark):
#   pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
./scripts/get_datasets.sh   # puts the Common Voice, RAVDESS and CREMA-D subsets into Backend/data
uvicorn app.main:app --reload
```

The datasets are kept out of the working tree (`Backend/data/` is gitignored) but Common Voice and RAVDESS are stored in the repository history, and `scripts/get_datasets.sh` restores them. It also downloads 144 clips of CREMA-D (12 MB). The RAVDESS subset is licensed CC BY-NC-SA 4.0 (non-commercial use only); Common Voice is CC0.

[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) is made available under the [Open Database License](http://opendatacommons.org/licenses/odbl/1.0/); its authors ask users to fill in the short form linked from their repository. The subset has one clip by a woman and one by a man for each of the 6 emotions and 12 sentences, listed in `Backend/scripts/crema_d_subset.csv`.

There are [many more datasets](#more-datasets) to download, and [a choice of emotion models](#emotion-models): judge each of them on a dataset it wasn't trained on.

#### Using Miniconda (alternative)
```bash
# Initialize conda for your shell (Only if you have not used Conda before)
conda init cmd.exe

# Navigate to your project folder
cd Backend

# Create the environment with Python 3.11
conda create -n ECHO python=3.11 -y

# Activate the environment
conda activate ECHO

# Install PyTorch (pick the CUDA build for your GPU, see pytorch.org), then the rest
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
./scripts/get_datasets.sh   # on Windows, run this from Git Bash

# Start the backend server
uvicorn app.main:app --reload
```

Models are loaded (and on the first run downloaded) when they are first used. On Linux and macOS, `./start-dev.sh` in the repository root starts Redis, the backend and the frontend together once steps 1, 2 and 4 are done.

### 5. Access the Application
Open your browser and navigate to [http://localhost:8080](http://localhost:8080)

In development the frontend sends API calls to `/api`, and the Vite dev server forwards them to the backend on port 8000. Only port 8080 needs to be reachable from your browser, which matters when you work over SSH or VS Code port forwarding. To point the dev server at a backend elsewhere, set `VITE_PROXY_TARGET`. To skip the proxy and have the browser call a backend directly, set `VITE_API_BASE_URL`.

## Emotion Models

**WavLM** is right more often on new recordings. It is [WavLM Large](https://huggingface.co/microsoft/wavlm-large) with a small classifier of our own (`Backend/app/weights`, 1 MB), trained on nine datasets in seven languages. **Wav2Vec2** is [a model by r-f](https://huggingface.co/r-f/wav2vec-english-speech-emotion-recognition), trained on RAVDESS, TESS and SAVEE.

The share of clips each gets right, averaged over the emotions (guessing gives 14 to 25%):

| | WavLM | Wav2Vec2 |
| --- | --- | --- |
| EmoDB, German | **83%** | 54% |
| PAVOQUE, German | **78%** | 59% |
| CaFE, French | **66%** | 65% |
| nEMO, Polish | **58%** | 47% |
| Average of the nine datasets WavLM was trained on, each predicted by a version trained on the other eight | **55%** | 43% |
| RAVDESS | 65% | 97%, trained on it |
| TESS | 52% | 100%, trained on it |

Judge a model on a dataset it wasn't trained on; the page says so where it was. Emotions are hard to tell from the voice alone: people recognised the intended emotion in 41% of CREMA-D's clips ([Cao et al., 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4313618/)). Acted recordings are also clearer than everyday speech.

`python scripts/train_emotion_model.py` in `Backend` trains the classifier again and measures it, in about 10 minutes on a GPU. It only uses datasets whose licences allow commercial use.

## More Datasets

The samples are enough to try everything. 24 complete datasets with about 63,000 clips in 11 languages can be added, one at a time or all at once (9 GB to download):

```bash
cd Backend
pip install pyarrow                                  # most of the downloads need it
python scripts/get_datasets.py                       # lists them
python scripts/get_datasets.py crema-d-full tess     # or: all
```

They appear in the dataset menu when the page is reloaded, and a complete dataset takes the place of its sample. Whisper transcribes each dataset in its own language. Use Whisper Large v3 for Tamil, Hindi and Arabic: Base gets most Hindi and Tamil words wrong. On a dataset with more than 300 files, the page asks whether to predict 300 at random or all of them.

**Speech with emotions**

| Name | Dataset | Language | Clips | Download | Licence |
| --- | --- | --- | --- | --- | --- |
| `crema-d-full` | [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): 91 actors, 12 sentences, 6 emotions | English | 7,442 | 310 MB | ODbL 1.0 |
| `ravdess-full` | [RAVDESS](https://zenodo.org/records/1188976): 24 actors, 2 sentences, 8 emotions | English | 1,440 | 51 MB | CC BY-NC-SA 4.0 |
| `tess` | [TESS](https://doi.org/10.5683/SP2/E8H2MF): single words by an older and a younger woman, 7 emotions | English | 2,800 | 224 MB | CC BY-NC 4.0 |
| `enterface` | [eNTERFACE](https://huggingface.co/datasets/amu-cai/CAMEO): 42 people of 14 nations reacting to stories, 6 emotions | English | 1,257 | 120 MB | MIT |
| `jl-corpus` | [JL Corpus](https://huggingface.co/datasets/amu-cai/CAMEO): New Zealand English, 10 emotions, some of them subtle | English | 2,400 | 70 MB | CC0 |
| `emns` | [EMNS](https://huggingface.co/datasets/amu-cai/CAMEO): one British narrator, 8 emotions including sarcasm | English | 1,205 | 155 MB | Apache 2.0 |
| `emodb` | [EmoDB](https://zenodo.org/records/17651657): 10 German actors, 7 emotions | German | 816 | 111 MB | CC BY 4.0 |
| `pavoque` | [PAVOQUE](https://huggingface.co/datasets/amu-cai/CAMEO): one German actor, 5 styles | German | 5,442 | 373 MB | CC BY-NC-SA 4.0 |
| `cafe` | [CaFE](https://huggingface.co/datasets/amu-cai/CAMEO): 12 actors from Québec, 7 emotions | French | 936 | 54 MB | CC BY-NC-SA 4.0 |
| `oreau` | [Oréau](https://huggingface.co/datasets/amu-cai/CAMEO): 32 French speakers, 7 emotions | French | 502 | 19 MB | CC BY 4.0 |
| `emozionalmente` | [Emozionalmente](https://huggingface.co/datasets/amu-cai/CAMEO): 431 Italian amateurs, 7 emotions | Italian | 6,902 | 380 MB | CC BY 4.0 |
| `mesd` | [MESD](https://huggingface.co/datasets/amu-cai/CAMEO): Mexican Spanish words by adults and children, 6 emotions | Spanish | 862 | 14 MB | CC BY 4.0 |
| `nemo` | [nEMO](https://huggingface.co/datasets/amu-cai/CAMEO): 9 Polish actors, 6 emotions | Polish | 4,481 | 210 MB | CC BY-NC-SA 4.0 |
| `resd` | [RESD](https://huggingface.co/datasets/amu-cai/CAMEO): acted Russian dialogues, 7 emotions | Russian | 1,396 | 144 MB | MIT |
| `subesco` | [SUBESCO](https://huggingface.co/datasets/amu-cai/CAMEO): 20 Bengali speakers, 7 emotions | Bengali | 7,000 | 396 MB | CC BY 4.0 |

**Speech recognition**

| Name | Dataset | Language | Clips | Download | Licence |
| --- | --- | --- | --- | --- | --- |
| `librispeech` | [LibriSpeech](https://www.openslr.org/12): audiobooks, clear recordings | English | 2,620 | 350 MB | CC BY 4.0 |
| `librispeech-other` | [LibriSpeech (difficult)](https://www.openslr.org/12): audiobooks that are harder to understand | English | 2,939 | 333 MB | CC BY 4.0 |
| `edacc` | [EdAcc](https://groups.inf.ed.ac.uk/edacc/): real conversations in English with 24 accents | English | 8,756 | 3616 MB | CC BY-SA 4.0 |
| `fleurs-ta` | [FLEURS Tamil](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in Tamil | Tamil | 591 | 407 MB | CC BY 4.0 |
| `fleurs-hi` | [FLEURS Hindi](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in Hindi | Hindi | 418 | 250 MB | CC BY 4.0 |
| `fleurs-ar` | [FLEURS Arabic](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in Arabic | Arabic | 428 | 244 MB | CC BY 4.0 |
| `fleurs-es` | [FLEURS Spanish](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in Spanish | Spanish | 908 | 583 MB | CC BY 4.0 |
| `fleurs-fr` | [FLEURS French](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in French | French | 676 | 349 MB | CC BY 4.0 |
| `fleurs-de` | [FLEURS German](https://huggingface.co/datasets/google/fleurs): sentences from Wikipedia, read in German | German | 862 | 569 MB | CC BY 4.0 |

Only RAVDESS, TESS, CaFE, PAVOQUE and nEMO are limited to non-commercial use. Cite the authors of the datasets you use. Most emotion datasets come from [CAMEO](https://huggingface.co/datasets/amu-cai/CAMEO), a collection with the same form for all of them.

## Running with Docker

This runs the whole application (Redis, backend, and the built frontend behind nginx) on port 8080:

```bash
./Backend/scripts/get_datasets.sh      # once, restores the sample datasets
docker compose up --build              # CPU
docker compose -f compose.yml -f compose.gpu.yml up --build   # NVIDIA GPU (needs the NVIDIA Container Toolkit)
```

nginx serves the page and forwards `/api` to the backend, so everything is on one origin and no CORS setup is needed. Uploads, the database and model weights are kept in Docker volumes.

**Behind HTTPS:** put a TLS-terminating reverse proxy in front of port 8080 and set `COOKIE_SECURE=true`, so the session cookie is only sent over HTTPS. ECHO has no user accounts: anyone who can open the page can use it, so restrict access at the proxy if it shouldn't be public.

**Frontend and backend on different sites:** build the frontend with `VITE_API_BASE_URL=https://your-backend`, and on the backend set `ALLOWED_ORIGINS` to the frontend's origin, `COOKIE_SAMESITE=none` and `COOKIE_SECURE=true`. Browsers that block third-party cookies will not keep a session this way, so one origin is the better choice.

## Configuration

The backend reads these environment variables. With Docker Compose, `COOKIE_SECURE`, `PRELOAD_MODELS`, `EXTRA_MODELS`, `WHISPER_LANGUAGE`, `LOG_LEVEL`, `MAX_RESULTS_MB`, `OWN_MODELS_AT_ONCE`, `OWN_MODEL_MAX_MB` and `ECHO_PORT` (default `8080`) can be set in a `.env` file next to `compose.yml`; add others under `environment:` there.

| Variable | Default | Purpose |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis used for sessions and who owns which upload |
| `DATABASE_PATH` | `storage/echo.db` | SQLite file with results, datasets and jobs; created when missing |
| `MAX_RESULTS_MB` | `2048` | Size of the stored results above which those unused for longest are deleted |
| `EXTRA_MODELS` | empty | More models from Hugging Face for everyone, see below |
| `OWN_MODELS_AT_ONCE` | `2` | How many models that users added for themselves may be in memory at once; `0` turns this off |
| `OWN_MODEL_MAX_MB` | `4096` | Largest size of the weights of such a model |
| `OWN_MODEL_IDLE_SECONDS` | `3600` | How long such a model stays in memory without being used |
| `WHISPER_LANGUAGE` | `en` | Language Whisper transcribes your uploads and your own datasets in; empty detects it per clip. The other datasets have their own |
| `EMOTION_TEMPERATURE` | empty | Divides the scores of the built-in emotion models before they become percentages. By default each has its own value, so confidence matches how often it is right on new speech; `1` turns it off |
| `OMP_NUM_THREADS` | 4 with a GPU, else all cores | Threads of the processor that the models use |
| `MAX_SALIENCY_SECONDS` | `12` | Longest part of a clip the emotion model is explained on; memory use grows with its square |
| `PRELOAD_MODELS` | empty | Models to load at startup, comma-separated: `whisper-base`, `whisper-large`, `wavlm`, `wav2vec2`, or the id of an extra model |
| `SESSION_TTL_SECONDS` | `86400` | How long an unused session and its uploads are kept |
| `UPLOAD_SWEEP_INTERVAL_SECONDS` | `3600` | How often uploads of expired sessions are deleted; `0` disables it |
| `MAX_UPLOAD_MB` / `MAX_REQUEST_MB` | `100` / `500` | Size limit per file / per request (nginx has its own limit in `Frontend/nginx.conf`) |
| `ALLOWED_ORIGINS` | local dev origins | Origins allowed to call the API from another site, comma-separated |
| `COOKIE_SECURE` / `COOKIE_SAMESITE` / `COOKIE_DOMAIN` | `false` / `lax` / unset | Session cookie attributes |
| `LOG_LEVEL` | `INFO` | Detail of the backend's logs |

### More models

`EXTRA_MODELS` adds models from Hugging Face to the model menu, as a comma-separated list of `task:repository`. The task is `transcription` (Whisper models) or `emotion` (audio classifiers based on Wav2Vec2, HuBERT or WavLM):

```bash
EXTRA_MODELS="transcription:openai/whisper-small,emotion:superb/hubert-base-superb-er"
```

A model's id is its repository name without the owner, such as `whisper-small`. Weights are downloaded on first use. Only add models from sources you trust.

## How It Works

**One line of work per model.** Each model computes one thing at a time, in a thread of its own, so the server keeps answering while models work. What someone waits for in front of the screen goes before work on whole datasets. Identical requests that come in together are computed once, and work nobody waits for any more is dropped before it starts.

**Jobs.** Work on many files (predictions, embeddings, audio features, layers or voices of a dataset) is a job of the backend. It goes on when the page is closed or reloaded, can be paused, and is picked up again after a restart:

| Request | Purpose |
| --- | --- |
| `POST /jobs` | Start a job with `kind`, `model`, `dataset` and `files`; the same job is joined, not started twice |
| `GET /jobs` | The unfinished jobs of the session |
| `GET /jobs/{id}?after=N` | Progress, and the outcomes after the first N |
| `POST /jobs/{id}/pause`, `/resume` | Hold and continue it |
| `DELETE /jobs/{id}` | Cancel it |

**Storage.** Results, custom datasets and jobs are in one SQLite file (`DATABASE_PATH`). Results on the built-in datasets stay until `MAX_RESULTS_MB` is reached; those on your own files are deleted 24 hours after they were last used. The file can be deleted while the backend is stopped: results are computed again, but custom datasets are lost.

Run one backend process: the lines of work and the jobs live in it, and each process would load its own copy of the models.

### Types of the API

`Backend/app/api/schemas.py` describes every request and response. The interface's TypeScript types are generated from it, so a change on one side that the other side doesn't know is a type error. After changing a route or a schema:

```bash
cd Backend && python scripts/export_openapi.py     # writes openapi.json
cd ../Frontend && npm run types                    # writes src/types/schema.d.ts
```

CI fails if either file is out of date. While the backend runs, the API can be read and tried at [http://localhost:8000/docs](http://localhost:8000/docs).

## Project Structure

```
ECHO/
├── Frontend/                # React frontend application
│   ├── src/
│   │   ├── components/      # analysis, audio, charts, common, dataset, evaluation, layout, panels, predictions, timeline, tour, ui, visualization
│   │   ├── contexts/        # Shared embedding state
│   │   ├── hooks/           # Custom React hooks
│   │   ├── lib/             # API access and helpers
│   │   ├── pages/           # Page components
│   │   └── types/           # Types of the API, generated from Backend/openapi.json
│   ├── Dockerfile
│   └── nginx.conf           # Serves the build and forwards /api
│
├── Backend/                 # FastAPI backend application
│   ├── app/
│   │   ├── api/routes/      # Endpoints, one module per feature
│   │   ├── core/            # Settings, sessions, security, database, lines of work
│   │   └── services/        # Models, results, jobs, datasets, perturbations, upload cleanup
│   ├── data/                # Sample datasets (not tracked; see scripts/get_datasets.sh and .py)
│   ├── tests/               # Backend tests
│   ├── uploads/             # User-uploaded audio files (not tracked)
│   ├── storage/             # The database (not tracked)
│   ├── openapi.json         # Description of the API, generated
│   ├── docker-compose.yml   # Redis only, for development
│   └── Dockerfile
│
├── .github/workflows/ci.yml # Checks run on every pull request
├── compose.yml              # The whole application in Docker
├── compose.gpu.yml          # GPU support for compose.yml
└── start-dev.sh             # Starts everything for development
```

## Available Scripts

### Frontend
- `npm run dev` - Start development server
- `npm run build` - Build for production
- `npm run lint` - Run ESLint
- `npm run typecheck` - Type-check (TypeScript strict mode)
- `npm run types` - Generate the API types from `Backend/openapi.json`
- `npm test` - Run the Vitest component and helper tests
- `npm run preview` - Preview production build

### Backend
- `pytest` - Run backend tests (`pytest -m "not models"` skips the tests that need model weights)
- `uvicorn app.main:app --reload` - Start the API server in development mode
- `python scripts/get_datasets.py` - List and download datasets
- `python scripts/train_emotion_model.py` - Train the classifier of the WavLM emotion model
- `python scripts/export_openapi.py` - Write the description of the API to `openapi.json`

## Usage

1. **Upload Audio Data**: Use *Upload* or *Record*, or drop audio files anywhere on the page
2. **Select Models**: Choose from available audio models for analysis
3. **Explore Visualizations**:
   - *Timeline* shows what is heard, what is written, what mattered and where the model looked, moment by moment
   - View model predictions and confidence scores
   - Explore attention patterns and embedding spaces
   - Generate saliency maps to highlight important audio regions
   - Click a word of the transcript to hear it and to see what it is based on
4. **Apply Perturbations**: Change a file yourself under *Perturbation*, or follow a whole curve under *Robustness*
5. **Analyze Results**: *Results* scores the model on the dataset, as a whole and by group, and *Compare* puts a second model next to it. **Report (PDF)** opens a page to print or save as a PDF
6. **Look inside the model**: *Layers* shows what the model knows about a clip after each of its layers
7. **Find out who speaks**: *Voices* compares the voices of two clips, and finds the clips of a dataset that sound like the selected one
8. **Keep or share it**: *Views* has a link to what is on screen and saves views in your browser. Links can't include your own uploads and datasets, which belong to your browser session

### Labels for your own datasets

Under *Manage Datasets*, add a CSV file (up to 5 MB) to a dataset to have predictions scored against it. It needs a header with `filename` and at least one of `text` (what is said) and `emotion`; other columns, such as `speaker`, `gender` or `accent`, can colour the plot and split the results into groups:

```csv
filename,text,emotion,speaker
clip1.wav,It's eleven o'clock,angry,anna
clip2.wav,I'm on my way to the meeting,neutral,ben
```

### Your own model

*Own model* takes the name of a model on Hugging Face (`owner/name`) or the link to it. Everything in ECHO works with it as with the built-in models. It can be

- a Whisper model for transcription, such as one you fine-tuned
- an emotion classifier based on Wav2Vec2, HuBERT or WavLM

The repository needs the weights as `model.safetensors`, and the files of the processor. Recent versions of Transformers write both: `model.push_to_hub("you/name")` and `processor.push_to_hub("you/name")`.

**What the server keeps:** nothing on disk. The files are deleted as soon as the model is in memory. Without use it leaves the memory after an hour, and is downloaded again when you come back to it. Each user can have one model at a time. Only you can use it, and its results are deleted when you remove or replace it, or once they haven't been used for a day.

**Private models** need a [token](https://huggingface.co/settings/tokens). Make one that can only read this model. It is held in memory while the model is on the server, isn't written to disk or to the log, and is sent to nobody but Hugging Face. As it travels to the ECHO server first, enter it only if you trust that server and reach it over HTTPS.

**Safety:** other weight formats can contain programs, so only `safetensors` is accepted, and no code from a repository is downloaded or run.

### Results by group

*Results* can be split by any column of the dataset that puts its files into a few groups, and by clip length. Numbers such as ages are put into ranges.

- The line around each value is its 95% range: where the value would probably be with more speakers and files like these.
- A group is called better or worse only if it differs from all other files by more than chance explains. The more groups a split has, the larger the difference has to be, so that comparing many groups doesn't turn up differences by accident
- Clips of the same speaker resemble each other, so the ranges depend on the number of speakers rather than clips, if the dataset has a `speaker` column. Without one, each file counts as its own speaker and the ranges can be too narrow
- For transcripts, a file counts at most as many errors as it has words. Otherwise the few files in which a model repeats itself would decide the result of their group

A difference between groups doesn't say what causes it: speakers with one accent may also have worse microphones or shorter clips.

### What the model has learned

*Layers* shows, for each layer of the model, how well the columns of the dataset (emotion, speaker, accent and so on) and the length, loudness and pitch of a clip can be read from what the layer gives out. A simple classifier is trained on some of the clips for that and tested on the others. WavLM on 600 clips of CREMA-D, for example, tells which of 91 speakers is heard for 79% of the clips in layer 6 but for far fewer in its last layer, while emotions are clearest in between.

- The classifier is tested on speakers it hasn't heard, if the dataset has a `speaker` column. Only to recognise the speakers themselves does it need to have heard them. Without the column the scores can be too good
- The same is done with shuffled labels, to see how far chance gets. What isn't better stays empty; about one in twenty properties that mean nothing will still look as if they were known
- Emotions differ in loudness and pitch, so the chart of a property also shows how far length, loudness and pitch get without the model
- At least 50 clips are needed. More clips give better scores and narrower ranges, so compare models on the same number of clips

That something can be read from a layer doesn't mean that the model uses it for its answer.

### Speaker identification

*Voices* uses a model of its own, whichever one is chosen in the menu: [ResNet293 by WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM), trained on 5,994 speakers. Of four models it confused the fewest voices on our datasets. It needs 130 MB of disk space and is downloaded on first use.

- **Same person or not?** gives the chance that two clips are of the same person. Between 10% and 90% it doesn't decide. On datasets that weren't used to work out these percentages, it was right as often as it said: 98% of the time where it said 98%, 39% where it said 40%
- **Find this voice** lists the clips of a dataset that sound most like the selected one. There is always a first place, also when the person isn't in the dataset
- **How well this works** measures it on datasets with a `speaker` column, as a whole and for groups such as gender, accent or emotion

What to expect, as the share of right answers to "same person or not?" (guessing gives 50%) for 600 clips each:

| | Right |
| --- | --- |
| EdAcc, clips of more than 8.5 seconds | 98% |
| CREMA-D, both clips calm | 98% |
| CREMA-D, clips with different emotions | 87% |
| EdAcc, clips of less than 1.5 seconds | 72% |

Noise and different microphones make it harder as well. The answers are no proof of who someone is.

**Privacy:** a voice identifies a person. What ECHO works out about the voices in your own recordings stays in the server's memory, is forgotten an hour after its last use, and is never written to disk. Compare only recordings of people who agree to it; in many countries the law requires that.

## Contributing

We welcome contributions! Please read our [Contributing Guidelines](CONTRIBUTING.md) for more information.

## Security

For security-related issues, please refer to our [Security Policy](SECURITY.md).

## Authors

- **Anas Hussaindeen** - [GitHub Profile](https://github.com/AnasSAV)
- **Chandupa Ambepitiya** - [GitHub Profile](https://github.com/Chand2103)
- **Dewmike Amarasinghe** - [GitHub Profile](https://github.com/DewmikeAmarasinghe)

## Mentor
- **Dr Uthayasanker Thayasivam** - NLP Researcher & Senior Lecturer and Head of Department at Computer Science & Engineering, University of Moratuwa, Sri Lanka

## Acknowledgments

- Inspired by Google's [Learning Interpretability Tool (LIT)](https://github.com/PAIR-code/lit)
- Speaker identification uses the ResNet293 model of [WeSpeaker](https://github.com/wenet-e2e/wespeaker) (CC BY 4.0), trained on VoxCeleb2
- Built with modern React ecosystem and TypeScript
- Special thanks to the open-source community for the amazing tools and libraries

## Roadmap

- [ ] Backend API enhancements for model serving
- [x] More Whisper and emotion models from Hugging Face
- [ ] Support for more audio model architectures
- [ ] Advanced perturbation techniques
- [ ] Real-time audio processing capabilities
- [x] Export functionality for visualizations
- [x] Datasets and transcripts in several languages
- [ ] Plugin system for custom analysis tools

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <sub>Built for audio model interpretability</sub>
</p>
