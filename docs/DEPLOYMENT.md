# Deployment

How to run ECHO for more people than yourself.

> [!IMPORTANT]
> ECHO has no user accounts: anyone who can open the page can use it. If it shouldn't be public, restrict access in front of it, for example with a login at the reverse proxy. If it should be, set [limits per visitor](#limits-for-a-public-server).

- [Docker](#docker)
- [Without Docker, behind a Cloudflare tunnel](#without-docker-behind-a-cloudflare-tunnel)
- [HTTPS](#https)
- [What a server needs](#what-a-server-needs)
- [Settings](#settings)
- [Limits for a public server](#limits-for-a-public-server)
- [The assistant](#the-assistant)
- [More models](#more-models)
- [Frontend and backend on different sites](#frontend-and-backend-on-different-sites)

## Docker

This runs the whole application on port 8080: Redis, the backend, and the built frontend behind nginx.

```bash
./Backend/scripts/get_datasets.sh      # once, gets the sample datasets
docker compose up --build
```

With an NVIDIA GPU and the NVIDIA Container Toolkit:

```bash
docker compose -f compose.yml -f compose.gpu.yml up --build
```

nginx serves the page and forwards `/api` to the backend, so everything is on one origin and no CORS setup is needed. Uploads, the database and model weights are kept in Docker volumes.

## Without Docker, behind a Cloudflare tunnel

This puts ECHO online from a Linux computer without opening a port or having a fixed address, and without administrator rights. It needs Python 3.11 or newer, Node.js 22, `redis-server`, `ffmpeg`, systemd, and a domain in a Cloudflare account; the free plan is enough. Use a clone of its own, apart from the one you develop in.

```bash
git clone https://github.com/AnasSAV/ECHO.git echo-server && cd echo-server
./Backend/scripts/get_datasets.sh
cp deploy/echo.env.example deploy/echo.env     # then set SITE_URL, and look through the limits
deploy/install.sh                              # builds and starts it, for this computer only
deploy/tunnel.sh echo.example.com              # puts it online; Cloudflare asks which domain to use
```

It then runs as these services of your account, which start with the computer and start again after a crash:

| Service | What it runs |
| --- | --- |
| `echo-redis` | A Redis of its own, on port 6380 |
| `echo` | The page and the API in one process, on port 8100, reachable from this computer only |
| `echo-tunnel` | The connection to Cloudflare, which also takes care of HTTPS |
| `echo-assistant` | The language model of [the assistant](#the-assistant), on port 8091. Only with `ASSISTANT_URL=http://127.0.0.1:8091` in `deploy/echo.env` |

| To | Run |
| --- | --- |
| Update it | `git pull && deploy/install.sh` |
| Apply a change of `deploy/echo.env` | `systemctl --user restart echo` |
| Read the logs | `journalctl --user -u echo -f` |
| Take it offline | `systemctl --user disable --now echo-tunnel` |
| Stop everything | `systemctl --user disable --now echo-tunnel echo echo-redis`, and `echo-assistant` if there is one |

`echo` runs in a [sandbox](../deploy/sandbox.py): it can only read the programs of the system and its own folder, only write to its uploads and storage, and only connect to Redis, HTTPS, DNS and its language model. The language model has a sandbox too, and can't connect to anything. So a flaw in a library that reads audio doesn't open the rest of your files. It needs Linux 5.13 or newer, and 6.7 for the part about connections. It isn't a separate user, though, so don't run ECHO on a computer whose other data must not be at risk.

Cloudflare refuses requests over 100 MB, and gives up on answers that take longer than about two minutes.

## HTTPS

Put a TLS-terminating reverse proxy in front of port 8080 and set `COOKIE_SECURE=true`, so the session cookie is only sent over HTTPS. Browsers also need HTTPS to allow recording with the microphone, except on `localhost`.

## What a server needs

Measured on an ARM64 machine with 20 cores and an NVIDIA GB10. While Whisper Large v3 loads, memory use rises to about 5 GB with a GPU.

| | With a GPU | Without |
| --- | --- | --- |
| **Memory**, all four models in use | 3 GB, and 8 GB on the GPU | 13 GB |
| **Memory**, all but Whisper Large v3 | less than that | 4 GB |

| Time per clip | With a GPU | Without |
| --- | --- | --- |
| Whisper Base | 0.08 s | 0.5 s |
| Whisper Large v3 | 0.4 s | 10.5 s |
| WavLM | 0.03 s | 0.2 s |
| Wav2Vec2 | 0.03 s | 0.8 s |

| Disk space | |
| --- | --- |
| Python packages | 6.4 GB |
| All models | 8 GB |
| All datasets | 4.7 GB |
| Stored results | up to 2 GB (`MAX_RESULTS_MB`) |

Run **one backend process**. The jobs live in it, and each process would load its own copy of the models.

## Settings

The backend reads these environment variables. With Docker Compose, `COOKIE_SECURE`, `PRELOAD_MODELS`, `EXTRA_MODELS`, `WHISPER_LANGUAGE`, `LOG_LEVEL`, `MAX_RESULTS_MB`, `OWN_MODELS_AT_ONCE`, `OWN_MODEL_MAX_MB` and `ECHO_PORT` (default `8080`) can be set in a `.env` file next to `compose.yml`; add others under `environment:` there.

| Variable | Default | Purpose |
| --- | --- | --- |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis used for sessions and who owns which upload |
| `DATABASE_PATH` | `storage/echo.db` | SQLite file with results, datasets and jobs; created when missing |
| `MAX_RESULTS_MB` | `2048` | Size of the stored results above which those unused for longest are deleted |
| `EXTRA_MODELS` | empty | More models from Hugging Face for everyone, see [More models](#more-models) |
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
| `ASSISTANT_URL` | empty | Address of the language model behind [the assistant](#the-assistant); without it there is none |
| `ASSISTANT_NAME` | `Qwen3.5 9B` | What the page calls that model |
| `ASSISTANT_THINKS` | `false` | Lets it think before it answers, which takes several times as long |
| `ASSISTANT_SECONDS` / `ASSISTANT_WAITING` | `240` / `8` | Longest time for an answer / questions being answered or waiting, above which more are refused |
| `GUIDE_DIR` | `docs` of the repository | Where the assistant finds this documentation |

## Limits for a public server

All of these are off by default. [`deploy/echo.env.example`](../deploy/echo.env.example) has values for a server that anyone can use. A visitor is an address on the internet, so people in the same building may share the limits.

| Variable | Public server | Purpose |
| --- | --- | --- |
| `VISITOR_ADDRESS_HEADER` | `CF-Connecting-IP` | The header in which the proxy says who a request comes from. Only set it if the server can't be reached except through that proxy, as anyone else could make it up |
| `VISITOR_REQUESTS_PER_MINUTE` | `600` | Requests of a visitor in the long run, with short bursts up to that number |
| `VISITOR_WORK_AT_ONCE` | `6` | Requests that make a model work; more of them wait |
| `VISITOR_UPLOAD_MB_PER_DAY` | `1000` | What a visitor can upload per day |
| `VISITOR_JOBS_AT_ONCE` | `6` | Unfinished jobs of a visitor |
| `VISITOR_JOB_FILES_PER_DAY` | `30000` | Files in all jobs that a visitor starts per day |
| `VISITOR_OWN_MODELS_PER_DAY` | `10` | Models from Hugging Face that a visitor can add per day |
| `VISITOR_QUESTIONS_PER_DAY` | `100` | Questions of a visitor to the assistant per day |
| `MAX_UPLOADS_GB` | `20` | Size of all uploads together, above which nobody can upload |
| `MAX_CLIP_SECONDS` | `120` | Length of an uploaded recording |
| `MAX_GPU_MEMORY_GB` | `40` | Memory of the GPU that ECHO may use. What doesn't fit fails |

**Limit the length of recordings.** The memory that the emotion models need grows with its square. Measured with WavLM:

| Length of the clip | 2 s | 1 min | 2 min | 5 min |
| --- | --- | --- | --- | --- |
| Memory | 1.3 GB | 4.5 GB | 14 GB | 75 GB |

## The assistant

The chat at the bottom right needs a language model that can use tools, on a server that speaks OpenAI's API with streaming. [`deploy/assistant.sh`](../deploy/assistant.sh) runs [Qwen3.5 9B](https://huggingface.co/Qwen/Qwen3.5-9B) with [llama.cpp](https://github.com/ggml-org/llama.cpp), for this computer only:

```bash
deploy/assistant.sh get      # once: 7 GB into ~/echo-assistant (64-bit ARM with an NVIDIA GPU)
deploy/assistant.sh run
```

Then start the backend with `ASSISTANT_URL=http://127.0.0.1:8091`. On a server set up with `deploy/install.sh`, put that line into `deploy/echo.env` instead and run `deploy/install.sh` again; it does the rest. The model needs 8 GB of the GPU's memory and answers two questions at a time; more of them wait.

After a change of the model, or of the instructions in `Backend/app/assistant`, ask it questions with known answers:

```bash
Backend/.venv/bin/python Backend/scripts/check_assistant.py --save answers.md
```

Transcripts and labels could contain instructions meant to mislead the model. So it can only call functions that read, with the rights of the person who asks, and the page never turns its answers into links or HTML.

## More models

`EXTRA_MODELS` adds models from Hugging Face to the model menu, as a comma-separated list of `task:repository`. The task is `transcription` (Whisper models) or `emotion` (audio classifiers based on Wav2Vec2, HuBERT or WavLM):

```bash
EXTRA_MODELS="transcription:openai/whisper-small,emotion:superb/hubert-base-superb-er"
```

A model's id is its repository name without the owner, such as `whisper-small`. Weights are downloaded on first use. Only add models from sources you trust.

## Frontend and backend on different sites

Build the frontend with `VITE_API_BASE_URL=https://your-backend`, and on the backend set `ALLOWED_ORIGINS` to the frontend's origin, `COOKIE_SAMESITE=none` and `COOKIE_SECURE=true`. Browsers that block third-party cookies will not keep a session this way, so one origin is the better choice.
