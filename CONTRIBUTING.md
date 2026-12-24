# Contributing to ECHO

Thank you for helping! Bug reports, ideas, documentation and code are all welcome. By taking part you agree to the [code of conduct](CODE_OF_CONDUCT.md).

## Reporting bugs and suggesting features

Use the [issue forms](https://github.com/AnasSAV/ECHO/issues/new/choose). For a bug, the most helpful things are the steps to reproduce it, and the model and dataset you used. Report security problems [privately](SECURITY.md). For a larger change, open an issue first, so we can agree on the approach before you put work into it.

## Setting up

Fork the repository, clone your fork without `--depth`, and follow [Installation](docs/INSTALLATION.md). In short, you need Python 3.11 or newer, Node.js 22.22 or newer, and Redis. Then:

```bash
./start-dev.sh      # Redis, backend on port 8000, frontend on port 8080; both reload when you save
```

The [architecture notes](docs/ARCHITECTURE.md) explain how the parts work together.

## Making a change

1. Create a branch from `main`: `feature/short-description`, `bugfix/issue-number`, `docs/description` or `refactor/description`.
2. Make the change, with a test for new behaviour.
3. Run the checks below.
4. Update the guides in `docs/`, and add a line to `CHANGELOG.md` if people would notice the change.
5. Open a pull request to `main`, and link the issue it closes with "Closes #123". A maintainer reviews and merges it.

### Checks

Frontend, in `Frontend/`:

```bash
npm run lint          # ESLint; CI fails on warnings too
npm run typecheck     # TypeScript in strict mode
npm test              # Vitest and Testing Library
npm run build
```

Backend, in `Backend/`, with the virtual environment activated:

```bash
python -m pyflakes app scripts                  # pip install pyflakes
python -m pytest -m "not slow and not models"   # fast, no model weights needed
python -m pytest                                # everything
```

CI runs all of these except the slow tests and those that need model weights, and also tests the Docker images. **Run the full backend suite yourself when you change model code.** Mark a test that needs real weights with `@pytest.mark.models`.

### Changing the API

The interface's types are generated from the backend. After changing a route or a schema, run both and commit the results:

```bash
cd Backend && python scripts/export_openapi.py     # writes openapi.json
cd ../Frontend && npm run types                    # writes src/types/schema.d.ts
```

### Style

- **Python:** PEP 8, with type hints on what other modules use.
- **TypeScript:** what ESLint says. Use the components in `src/components/ui` before adding new ones.
- **Texts in the interface:** plain words. Every chart has a "How to read this" note that says what it shows and what it doesn't.
- **Accessibility:** everything works with the keyboard, in light and dark mode, and on a small screen.

### Other scripts

| Command | What it does |
| --- | --- |
| `python scripts/get_datasets.py` | Lists and downloads datasets |
| `python scripts/train_emotion_model.py` | Trains the classifier of the WavLM emotion model |
| `uvicorn app.main:app --reload` | Starts only the backend |
| `npm run dev` | Starts only the frontend |
| `npm run preview` | Shows the production build |
