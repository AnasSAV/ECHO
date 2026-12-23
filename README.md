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
* **Model Comparison**: Two models side by side, on one file and on a whole dataset
* **Perturbation Tools**: Add noise, mask time or frequencies, and change pitch or speed
* **Robustness Curves**: Follow the prediction as noise, pitch or speed changes step by step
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
* **Models**: Transformer-based audio models (Whisper, Wav2Vec2)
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

**Use CREMA-D to judge the emotion model.** The model was trained on RAVDESS, so its results there are far too good. CREMA-D is new to it, and difficult: people listening to the audio alone recognised the intended emotion in 41% of clips ([Cao et al., 2014](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4313618/)).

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

The backend reads these environment variables. With Docker Compose, `COOKIE_SECURE`, `PRELOAD_MODELS`, `EXTRA_MODELS`, `WHISPER_LANGUAGE`, `LOG_LEVEL`, `MAX_RESULTS_MB` and `ECHO_PORT` (default `8080`) can be set in a `.env` file next to `compose.yml`; add others under `environment:` there.

| Variable | Default | Purpose |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis used for sessions and who owns which upload |
| `DATABASE_PATH` | `storage/echo.db` | SQLite file with results, datasets and jobs; created when missing |
| `MAX_RESULTS_MB` | `2048` | Size of the stored results above which those unused for longest are deleted |
| `EXTRA_MODELS` | empty | More models from Hugging Face, see below |
| `WHISPER_LANGUAGE` | `en` | Language Whisper transcribes in; empty detects it per clip |
| `EMOTION_TEMPERATURE` | `4.75` | Divides the emotion scores before they become percentages, so confidence matches how often the model is right on new speech; `1` turns it off |
| `MAX_SALIENCY_SECONDS` | `12` | Longest part of a clip the emotion model is explained on; memory use grows with its square |
| `PRELOAD_MODELS` | empty | Models to load at startup, comma-separated: `whisper-base`, `whisper-large`, `wav2vec2`, or the id of an extra model |
| `SESSION_TTL_SECONDS` | `86400` | How long an unused session and its uploads are kept |
| `UPLOAD_SWEEP_INTERVAL_SECONDS` | `3600` | How often uploads of expired sessions are deleted; `0` disables it |
| `MAX_UPLOAD_MB` / `MAX_REQUEST_MB` | `100` / `500` | Size limit per file / per request (nginx has its own limit in `Frontend/nginx.conf`) |
| `ALLOWED_ORIGINS` | local dev origins | Origins allowed to call the API from another site, comma-separated |
| `COOKIE_SECURE` / `COOKIE_SAMESITE` / `COOKIE_DOMAIN` | `false` / `lax` / unset | Session cookie attributes |
| `LOG_LEVEL` | `INFO` | Detail of the backend's logs |

### More models

`EXTRA_MODELS` adds models from Hugging Face to the model menu, as a comma-separated list of `task:repository`. The task is `transcription` (Whisper models) or `emotion` (audio classifiers based on Wav2Vec2 or HuBERT):

```bash
EXTRA_MODELS="transcription:openai/whisper-small,emotion:superb/hubert-base-superb-er"
```

A model's id is its repository name without the owner, such as `whisper-small`. Weights are downloaded on first use. Only add models from sources you trust.

## How It Works

**One line of work per model.** Each model computes one thing at a time, in a thread of its own, so the server keeps answering while models work. What someone waits for in front of the screen goes before work on whole datasets. Identical requests that come in together are computed once, and work nobody waits for any more is dropped before it starts.

**Jobs.** Work on many files (predictions, embeddings or audio features of a dataset) is a job of the backend. It goes on when the page is closed or reloaded, can be paused, and is picked up again after a restart:

| Request | Purpose |
| --- | --- |
| `POST /jobs` | Start a job with `kind`, `model`, `dataset` and `files`; the same job is joined, not started twice |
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
│   ├── data/                # Sample datasets (not tracked; see scripts/get_datasets.sh)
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
5. **Analyze Results**: *Results* scores the model on the dataset, and *Compare* puts a second model next to it. **Report (PDF)** opens a page to print or save as a PDF
6. **Keep or share it**: *Views* has a link to what is on screen and saves views in your browser. Links can't include your own uploads and datasets, which belong to your browser session

### Labels for your own datasets

Under *Manage Datasets*, add a CSV file (up to 5 MB) to a dataset to have predictions scored against it. It needs a header with `filename` and at least one of `text` (what is said) and `emotion`; other columns can be used to colour the plot:

```csv
filename,text,emotion,speaker
clip1.wav,It's eleven o'clock,angry,anna
clip2.wav,I'm on my way to the meeting,neutral,ben
```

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
- Built with modern React ecosystem and TypeScript
- Special thanks to the open-source community for the amazing tools and libraries

## Roadmap

- [ ] Backend API enhancements for model serving
- [x] More Whisper and emotion models from Hugging Face
- [ ] Support for more audio model architectures
- [ ] Advanced perturbation techniques
- [ ] Real-time audio processing capabilities
- [x] Export functionality for visualizations
- [ ] Multi-language support
- [ ] Plugin system for custom analysis tools

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <sub>Built for audio model interpretability</sub>
</p>
