# Installation

The [quick start](../README.md#quick-start) is the short version of this page. To run ECHO for other people, see [Deployment](DEPLOYMENT.md).

- [What you need](#what-you-need)
- [Set up the backend](#set-up-the-backend)
- [Set up the frontend](#set-up-the-frontend)
- [Start everything](#start-everything)
- [If something doesn't work](#if-something-doesnt-work)

## What you need

- **Python 3.11 or newer**
- **Node.js 22.22 or newer**, with npm
- **Redis**, either through Docker or installed as `redis-server`
- **git** with the full history of the repository, as two of the sample datasets are in it
- About 16 GB of free disk space for the Python packages and all models. [More datasets](MODELS_AND_DATASETS.md#more-datasets) need extra space

A GPU is optional. Without one, every model but Whisper Large v3 predicts a clip within a second; see [what a server needs](DEPLOYMENT.md#what-a-server-needs).

## Set up the backend

```bash
git clone https://github.com/AnasSAV/ECHO.git
cd ECHO/Backend
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
./scripts/get_datasets.sh          # on Windows, run this from Git Bash
```

**NVIDIA GPU:** install the build of PyTorch for your version of CUDA before the other packages. For CUDA 13, which also covers ARM64 machines such as DGX Spark:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

**Conda** works as well. Replace the lines about the virtual environment with:

```bash
conda create -n ECHO python=3.11 -y
conda activate ECHO
```

`start-dev.sh` expects the environment in `Backend/.venv`, so with Conda start the parts [one by one](#start-everything).

## Set up the frontend

```bash
cd Frontend
npm install
```

## Start everything

On Linux and macOS, from the root of the repository:

```bash
./start-dev.sh
```

It uses a Redis that is already running, or starts one with Docker or `redis-server`. Ctrl+C stops everything it started.

To start the parts one by one, for example on Windows, use a terminal for each:

```bash
cd Backend && docker compose up -d                   # Redis
cd Backend && uvicorn app.main:app --reload          # backend on port 8000, with the environment activated
cd Frontend && npm run dev                           # frontend on port 8080
```

Then open <http://localhost:8080>. Models are downloaded and loaded when they are first used, so the first prediction takes longer.

**On another computer:** the page sends its requests to `/api`, and the Vite server forwards them to port 8000. Only port 8080 has to be reachable from your browser, which matters when you work over SSH or with VS Code port forwarding. To use a backend elsewhere, set `VITE_PROXY_TARGET`. To have the browser call a backend directly, set `VITE_API_BASE_URL`.

## If something doesn't work

| What you see | What to do |
| --- | --- |
| "No Redis found" | Install `redis-server`, or give your user access to Docker |
| No files in the table | Run `Backend/scripts/get_datasets.sh`, then reload the page |
| "Dataset commit not found locally" | The clone has no history. The script fetches it; if that fails, clone again without `--depth` |
| The first prediction takes minutes | The model is being downloaded. Whisper Large v3 is about 3 GB |
| npm warns about the version of Node.js | Update to Node.js 22.22 or newer |
| Out of memory | Use Whisper Base instead of Whisper Large v3 |
