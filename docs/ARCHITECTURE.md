# Architecture

How ECHO works inside, for people who want to change it.

The [README](../README.md#architecture) has a diagram of the parts.

- [One line of work per model](#one-line-of-work-per-model)
- [Jobs](#jobs)
- [Storage](#storage)
- [A public server](#a-public-server)
- [The assistant](#the-assistant)
- [Types of the API](#types-of-the-api)
- [Project structure](#project-structure)

## One line of work per model

Each model computes one thing at a time, in a thread of its own, so the server keeps answering while models work. What someone waits for in front of the screen goes before work on whole datasets. Identical requests that come in together are computed once, and work nobody waits for any more is dropped before it starts.

Run one backend process: the lines of work and the jobs live in it, and each process would load its own copy of the models.

## Jobs

Work on many files (predictions, embeddings, audio features, layers or voices of a dataset) is a job of the backend. It goes on when the page is closed or reloaded, can be paused, and is picked up again after a restart:

| Request | Purpose |
| --- | --- |
| `POST /jobs` | Start a job with `kind`, `model`, `dataset` and `files`; the same job is joined, not started twice |
| `GET /jobs` | The unfinished jobs of the session |
| `GET /jobs/{id}?after=N` | Progress, and the outcomes after the first N |
| `POST /jobs/{id}/pause`, `/resume` | Hold and continue it |
| `DELETE /jobs/{id}` | Cancel it |

## Storage

Results, custom datasets and jobs are in one SQLite file (`DATABASE_PATH`). Results on the built-in datasets stay until `MAX_RESULTS_MB` is reached; those on your own files are deleted 24 hours after they were last used. The file can be deleted while the backend is stopped: results are computed again, but custom datasets are lost.

A session is a random id in an `HttpOnly` cookie, kept in Redis, and decides which uploads, datasets and results someone can see. Models that users add and the voices in their recordings are only ever in memory.

## A public server

`deploy/install.sh` runs `app/site.py` instead of `app/main.py`: the page and the API in one process, with the API under `/api`, as nginx does in Docker. `core/visitors.py` counts what each visitor uses up, in memory. [Deployment](DEPLOYMENT.md#without-docker-behind-a-cloudflare-tunnel) covers the rest.

## The assistant

A language model on a server of its own (`ASSISTANT_URL`) answers questions in a loop: it asks for a lookup, reads the result, and asks again or answers. The code is in `Backend/app/assistant`:

- `tools.py` has what it can look up. The tools call the same functions as the page, with the request of the person who asks, so they see no more than that person and use the stored results. All of them only read.
- `conversation.py` has the instructions and the loop, with limits on rounds, lookups and time. The answer is sent as events: what is being looked up, numbered sources, and the text piece by piece.
- `numbers.py` looks for numbers in the answer that none of the sources has. The model gets one chance to correct them, and what stays is pointed out.
- `charts.py` reads the numbers behind charts that people ask about. The page sends them with a few sentences on what they come to (`Frontend/src/lib/chartNumbers.ts`), as small models judge numbers badly. Results are only named, and looked up again on the server.

The conversation lives in the browser, which sends it along with each question. The server stores and logs nothing of it.

## Types of the API

`Backend/app/api/schemas.py` describes every request and response. The interface's TypeScript types are generated from it, so a change on one side that the other side doesn't know is a type error. After changing a route or a schema:

```bash
cd Backend && python scripts/export_openapi.py     # writes openapi.json
cd ../Frontend && npm run types                    # writes src/types/schema.d.ts
```

CI fails if either file is out of date. While the backend runs, the API can be read and tried at [http://localhost:8000/docs](http://localhost:8000/docs).

## Project structure

```
ECHO/
├── Frontend/                # React frontend application
│   ├── src/
│   │   ├── components/      # analysis, assistant, audio, charts, common, dataset, evaluation, layout, models, panels, predictions, timeline, tour, ui, visualization, voices
│   │   ├── contexts/        # Shared state: embeddings, the assistant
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
│   │   ├── assistant/       # Answers questions with a language model and lookups
│   │   ├── core/            # Settings, sessions, security, database, lines of work
│   │   ├── services/        # Models, results, jobs, datasets, perturbations, upload cleanup
│   │   └── weights/         # Our emotion classifier for WavLM (1 MB)
│   ├── data/                # Sample datasets (not tracked; see scripts/get_datasets.sh and .py)
│   ├── scripts/             # Datasets, training of the emotion classifier, description of the API, test questions for the assistant
│   ├── tests/               # Backend tests
│   ├── uploads/             # User-uploaded audio files (not tracked)
│   ├── storage/             # The database (not tracked)
│   ├── openapi.json         # Description of the API, generated
│   ├── docker-compose.yml   # Redis only, for development
│   └── Dockerfile
│
├── deploy/                  # ECHO as a public server, without Docker
├── docs/                    # Guides and screenshots
├── .github/workflows/ci.yml # Checks run on every pull request
├── compose.yml              # The whole application in Docker
├── compose.gpu.yml          # GPU support for compose.yml
└── start-dev.sh             # Starts everything for development
```
