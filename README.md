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
* **Waveform Visualization**: Interactive waveform viewer with playback controls
* **Model Prediction Analysis**: Examine model predictions and confidence scores
* **Attention Visualization**: Explore attention patterns in transformer-based audio models
* **Embedding Analysis**: Visualize high-dimensional audio embeddings in 2D/3D space
* **Saliency Mapping**: Identify important regions in audio input using gradient-based methods
* **Perturbation Tools**: Apply various audio perturbations to test model robustness
* **Interactive Dashboard**: Comprehensive interface for exploring model behavior

## Tech Stack

* **Frontend**: React 18 + TypeScript + Vite
* **UI Framework**: Tailwind CSS + shadcn/ui components
* **State Management**: TanStack Query
* **Data Visualization**: Custom React components with Chart.js integration
* **Audio Processing**: Web Audio API
* **Backend**: FastAPI + Python 3.11
* **Models**: Transformer-based audio models (Whisper, Wav2Vec2)
* **Storage**: Redis for caching predictions and results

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
./scripts/get_datasets.sh   # restores the Common Voice and RAVDESS subsets into Backend/data
uvicorn app.main:app --reload
```

The datasets are kept out of the working tree (`Backend/data/` is gitignored) but are stored in the repository history; `scripts/get_datasets.sh` restores them. The RAVDESS subset is licensed CC BY-NC-SA 4.0 (non-commercial use only); Common Voice is CC0.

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

### 5. Access the Application
Open your browser and navigate to [http://localhost:8080](http://localhost:8080)

In development the frontend sends API calls to `/api`, and the Vite dev server forwards them to the backend on port 8000. Only port 8080 needs to be reachable from your browser, which matters when you work over SSH or VS Code port forwarding. To point the dev server at a backend elsewhere, set `VITE_PROXY_TARGET`. To skip the proxy and have the browser call a backend directly (for example in a production build), set `VITE_API_BASE_URL`.


## Project Structure

```
ECHO/
├── Frontend/                # React frontend application
│   ├── components/          # React components
│   │   ├── analysis/        # Analysis and perturbation tools
│   │   ├── audio/           # Audio visualization components
│   │   ├── layout/          # Layout components
│   │   ├── panels/          # Dashboard panels
│   │   ├── ui/              # Reusable UI components
│   │   └── visualization/   # Data visualization components
│   ├── hooks/               # Custom React hooks
│   ├── lib/                 # Utility functions
│   └── pages/               # Page components
│
├── Backend/                 # FastAPI backend application
│   ├── app/                 # Application code
│   │   ├── api/             # API routes and endpoints
│   │   ├── core/            # Core functionality
│   │   └── services/        # Business logic services
│   ├── data/                # Sample datasets
│   ├── tests/               # Backend tests
│   └── uploads/             # User-uploaded audio files
│
├── CODE_OF_CONDUCT.md       # Community guidelines
├── CONTRIBUTING.md          # Contribution guidelines
├── LICENSE                  # MIT License
├── README.md                # Project documentation
└── SECURITY.md              # Security policy
```

## Available Scripts

### Frontend
- `npm run dev` - Start development server
- `npm run build` - Build for production
- `npm run lint` - Run ESLint
- `npm run typecheck` - Type-check (TypeScript strict mode)
- `npm test` - Run the Vitest component and helper tests
- `npm run preview` - Preview production build

### Backend
- `pytest` - Run backend tests (`pytest -m "not slow"` skips the model-accuracy runs)
- `uvicorn app.main:app --reload` - Start the API server in development mode
- Set `LOG_LEVEL=DEBUG` (default `INFO`) for more detailed backend logs

## Usage

1. **Upload Audio Data**: Use the audio uploader to load your audio files
2. **Select Models**: Choose from available audio models for analysis
3. **Explore Visualizations**:
   - Examine waveforms and spectrograms
   - View model predictions and confidence scores
   - Explore attention patterns and embedding spaces
   - Generate saliency maps to highlight important audio regions
4. **Apply Perturbations**: Test model robustness with various audio perturbations
5. **Analyze Results**: Use the interactive dashboard to gain insights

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
- [ ] Support for more audio model architectures
- [ ] Advanced perturbation techniques
- [ ] Real-time audio processing capabilities
- [ ] Export functionality for visualizations
- [ ] Multi-language support
- [ ] Plugin system for custom analysis tools

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <sub>Built for audio model interpretability</sub>
</p>
