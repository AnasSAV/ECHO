<div align="center">

<img src="docs/assets/echo-logo.png" width="360" alt="ECHO">

**See why a speech model answers the way it does.**

ECHO (Explainable Computation for Hearing Outputs) is an open-source tool to look inside models<br>
for speech recognition, emotion recognition and speaker identification, in your browser.

[![CI](https://github.com/AnasSAV/ECHO/actions/workflows/ci.yml/badge.svg)](https://github.com/AnasSAV/ECHO/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/AnasSAV/ECHO)](https://github.com/AnasSAV/ECHO/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](Backend/requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](Backend/requirements.txt)
[![React](https://img.shields.io/badge/React-18-149eca?logo=react&logoColor=white)](Frontend/package.json)
[![Stars](https://img.shields.io/github/stars/AnasSAV/ECHO?style=flat)](https://github.com/AnasSAV/ECHO)

[**Quick start**](#quick-start) · [User guide](docs/USER_GUIDE.md) · [Models and datasets](docs/MODELS_AND_DATASETS.md) · [Architecture](docs/ARCHITECTURE.md) · [Deployment](docs/DEPLOYMENT.md) · [Changelog](CHANGELOG.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/timeline-dark.webp">
  <img src="docs/screenshots/timeline-light.webp" alt="ECHO with a clip of LibriSpeech: its waveform, spectrogram, words, saliency and attention on one time axis, next to a plot of the dataset and the transcript compared with the reference">
</picture>

</div>

## Why ECHO

Tools such as Google's [Learning Interpretability Tool](https://github.com/PAIR-code/lit) made it easy to explore models for text and tables. Speech is harder: it unfolds over time, and it can be seen as a waveform, a spectrogram or words. ECHO is made for it.

- **Everything on one time axis.** Hear a word, see what the model wrote, which audio it depended on and where the model looked, all at the same moment.
- **Results you can trust.** Explanations can be put to the test, percentages are calibrated on speech the model hasn't heard, and groups are only called different when chance doesn't explain it.
- **Ask what it means.** Click **Ask** next to a chart and ask in your own words. The assistant looks things up in ECHO, names its sources, and says when the results can't tell.
- **Yours to run.** Audio is analysed on your own machine, a GPU is optional, and you can bring your own data and your own Hugging Face models.

## Features

| Area | What you get |
| --- | --- |
| **One clip** | Waveform, spectrogram, words, saliency and attention on a timeline; the transcript compared with the reference word by word |
| **Saliency** | Gradients, Grad-CAM, Integrated Gradients, GradientSHAP and LIME, for a transcript, a single word or an emotion, with a check of whether the explanation holds |
| **Attention** | Every layer and head, between words and over time |
| **Embeddings** | A whole dataset in 2D or 3D, coloured by emotion, speaker, errors or any other column |
| **Results** | Word error rate or accuracy, confusion matrix, worst files first, as CSV or a PDF report |
| **Fairness** | Results by speaker, gender, accent, age or clip length, with 95% ranges |
| **Robustness** | Noise, pitch, speed and masking, once or as a curve |
| **Comparison** | Two models side by side, on one file or a whole dataset |
| **Layers** | What a model has learned: from which layers emotion, speaker, sentence or accent can be read |
| **Voices** | Whether two clips are of the same person, who sounds alike, and how reliable that is |
| **Models** | Whisper Base and Large v3, WavLM and Wav2Vec2, plus your own from Hugging Face, which the server only holds in memory |
| **Data** | 24 datasets with about 63,000 clips in 11 languages to download, your own uploads, or the microphone |
| **Assistant** | A chat about any chart, result or clip on the page, with its sources. Optional: it runs on [an open language model on your own computer](docs/DEPLOYMENT.md#the-assistant), and nothing you ask leaves it |
| **Interface** | A tour, a "How to read this" note on every chart, dark mode, keyboard access, small screens, and links to what is on screen |

## Screenshots

<table>
  <tr>
    <td colspan="2"><img src="docs/screenshots/assistant.webp" alt="The assistant in a chat window on top of the results of Whisper Base by accent. Asked whether it is worse for some accents, it says that the results don't show that, as chance can explain the differences"><br><b>Assistant:</b> ask about a chart, and get an answer with its source</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/saliency.webp" alt="The parts of a clip that the transcript depends on, with the most important words listed"><br><b>Saliency:</b> which audio the transcript depends on</td>
    <td width="50%"><img src="docs/screenshots/attention.webp" alt="A matrix of how much each word attends to the words before it"><br><b>Attention:</b> which words the model looks back at</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/results.webp" alt="Accuracy and confusion matrix of WavLM on EmoDB"><br><b>Results:</b> a model scored on a dataset it hasn't seen</td>
    <td><img src="docs/screenshots/groups.webp" alt="Word error rates of Whisper Base by clip length, with ranges"><br><b>Results by group:</b> very short clips are much harder</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/robustness.webp" alt="A curve of the word error rate as noise gets louder"><br><b>Robustness:</b> when does noise break the transcript?</td>
    <td><img src="docs/screenshots/compare.webp" alt="The transcripts of Whisper Base and Whisper Large v3 side by side"><br><b>Comparison:</b> two models on the same clip</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/layers.webp" alt="A map of what can be read from each of the 24 layers of WavLM"><br><b>Layers:</b> what the model has learned, and where</td>
    <td><img src="docs/screenshots/voices.webp" alt="Two clips that are probably of the same person, and a list of similar voices"><br><b>Voices:</b> the same person or not?</td>
  </tr>
</table>

## Quick start

### With Docker

```bash
git clone https://github.com/AnasSAV/ECHO.git
cd ECHO
./Backend/scripts/get_datasets.sh      # sample datasets, once
docker compose up --build
```

For an NVIDIA GPU, use `docker compose -f compose.yml -f compose.gpu.yml up --build`.

### Without Docker

You need Python 3.11 or newer, [Node.js](https://nodejs.org) 22.22 or newer, and Redis (`redis-server`).

```bash
git clone https://github.com/AnasSAV/ECHO.git
cd ECHO
python3 -m venv Backend/.venv
Backend/.venv/bin/pip install -r Backend/requirements.txt
npm install --prefix Frontend
./Backend/scripts/get_datasets.sh      # sample datasets, once
./start-dev.sh
```

Either way, open <http://localhost:8080> and click a file. The first prediction takes longer, because the model is downloaded then. [Installation](docs/INSTALLATION.md) covers Windows, Conda, GPUs and common problems.

> [!TIP]
> The three sample datasets are enough to try everything. `python Backend/scripts/get_datasets.py` lists [24 more](docs/MODELS_AND_DATASETS.md#more-datasets).

> [!NOTE]
> ECHO has no user accounts. Before you put it on the internet, read [Deployment](docs/DEPLOYMENT.md).

## Architecture

```mermaid
flowchart LR
    UI["<b>React page</b><br/>in the browser"] -- "/api" --> Routes
    subgraph Backend["FastAPI backend"]
        Routes["<b>Routes</b><br/>one per feature"] --> Jobs["<b>Jobs</b><br/>on many files"] --> Models["<b>Models</b><br/>one thread each"]
        Routes --> Models
        Routes --> Assistant["<b>Assistant</b><br/>looks things up"]
    end
    Assistant -.-> LLM["<b>llama.cpp</b><br/>language model, optional"]
    Routes --- Redis[("<b>Redis</b><br/>sessions")]
    Jobs --- SQLite[("<b>SQLite</b><br/>results, jobs")]
    HF["<b>Hugging Face</b><br/>weights, on first use"] -.-> Models
    %% Keeps the boxes clear of GitHub's zoom buttons
    SQLite ~~~ Space[" "] ~~~ More[" "]
    style Space fill:none,stroke:none
    style More fill:none,stroke:none
```

The [architecture notes](docs/ARCHITECTURE.md) cover how work is queued, how jobs survive a restart, and what is stored where.

### Tech stack

| Layer | Technology |
| --- | --- |
| Frontend | [React 18](https://react.dev), TypeScript, [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com) with [shadcn/ui](https://ui.shadcn.com), [TanStack Query](https://tanstack.com/query), [Plotly](https://plotly.com/javascript/) |
| Backend | [FastAPI](https://fastapi.tiangolo.com), Python 3.11+, SQLite, [Redis](https://redis.io) |
| Models | [PyTorch](https://pytorch.org), [Transformers](https://huggingface.co/docs/transformers), [Captum](https://captum.ai), [librosa](https://librosa.org) |
| Assistant | [Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B) on [llama.cpp](https://github.com/ggml-org/llama.cpp), optional |
| Quality | Strict TypeScript with types generated from the API, ESLint, [Vitest](https://vitest.dev), [pytest](https://pytest.org), a Docker test on every pull request |

## Project layout

```text
Backend/
  app/              FastAPI application: routes, jobs, models, analyses, the assistant
  scripts/          Datasets, training of the emotion classifier, check of the assistant
  tests/            Backend tests
Frontend/
  src/              React application, with its tests next to the components
deploy/             ECHO as a public server, without Docker
docs/               Guides and screenshots
compose.yml         The whole application in Docker
start-dev.sh        Starts everything for development
```

## Roadmap

Suggestions are welcome in [issues](https://github.com/AnasSAV/ECHO/issues).

- [ ] Support for more audio model architectures
- [ ] Advanced perturbation techniques
- [ ] Real-time audio processing
- [ ] Plugin system for custom analysis tools
- [ ] Backend API enhancements for model serving

## Contributing

Bug reports, ideas and pull requests are welcome. [Contributing](CONTRIBUTING.md) covers setup, tests and conventions, and please see the [code of conduct](CODE_OF_CONDUCT.md). To report a security problem, follow the [security policy](SECURITY.md) instead of opening an issue.

## Authors

- **Anas Hussaindeen** ([@AnasSAV](https://github.com/AnasSAV))
- **Chandupa Ambepitiya** ([@Chand2103](https://github.com/Chand2103))
- **Dewmike Amarasinghe** ([@nolvrek](https://github.com/nolvrek))

**Mentor:** Dr Uthayasanker Thayasivam, NLP Researcher, Senior Lecturer and Head of the Department of Computer Science & Engineering, University of Moratuwa, Sri Lanka

If you use ECHO in your research, "Cite this repository" at the top of its GitHub page gives you the reference.

## Acknowledgments

- Google's [Learning Interpretability Tool](https://github.com/PAIR-code/lit), which inspired ECHO
- [WeSpeaker](https://github.com/wenet-e2e/wespeaker), whose ResNet293 model (CC BY 4.0, trained on VoxCeleb2) recognises the voices
- [CAMEO](https://huggingface.co/datasets/amu-cai/CAMEO) and the authors of all [datasets](docs/MODELS_AND_DATASETS.md#more-datasets)

## License

[MIT](LICENSE) © Anas Hussaindeen, Chandupa Ambepitiya and Dewmike Amarasinghe. Datasets and models have [licences of their own](docs/MODELS_AND_DATASETS.md#licences).
