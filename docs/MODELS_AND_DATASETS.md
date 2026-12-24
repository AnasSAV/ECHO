# Models and datasets

- [Built-in models](#built-in-models)
- [Emotion models](#emotion-models)
- [Sample datasets](#sample-datasets)
- [More datasets](#more-datasets)
- [Licences](#licences)

## Built-in models

| Model | Task | Good to know |
| --- | --- | --- |
| [Whisper Base](https://huggingface.co/openai/whisper-base) | Transcription | Small and fast; the default |
| [Whisper Large v3](https://huggingface.co/openai/whisper-large-v3) | Transcription | Far fewer errors, best with a GPU; use it for Tamil, Hindi and Arabic |
| WavLM | Emotion | Best on new recordings, see below |
| Wav2Vec2 | Emotion | Best on the datasets it was trained on |
| [WeSpeaker ResNet293](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM) | Speaker identification | Used by the *Voices* tab, whichever model is chosen |

Weights are downloaded from Hugging Face on first use. You can also [add your own model](USER_GUIDE.md#your-own-model) for yourself, or [more models for everyone](DEPLOYMENT.md#more-models) who uses your server.

## Emotion models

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

## Sample datasets

`Backend/scripts/get_datasets.sh` puts three small datasets into `Backend/data/`, which is not tracked by git:

| Dataset | Clips | Licence |
| --- | --- | --- |
| [Common Voice](https://commonvoice.mozilla.org): short sentences read by volunteers | 100 | CC0 |
| [RAVDESS](https://zenodo.org/records/1188976): acted emotions | 144 | CC BY-NC-SA 4.0 (non-commercial use only) |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): acted emotions | 144 | [Open Database License](http://opendatacommons.org/licenses/odbl/1.0/) |

Common Voice and RAVDESS come from the history of this repository, and CREMA-D is downloaded (12 MB). The authors of CREMA-D ask users to fill in the short form linked from their repository. Its subset has one clip by a woman and one by a man for each of the 6 emotions and 12 sentences, listed in `Backend/scripts/crema_d_subset.csv`.

## More datasets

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

## Licences

The MIT licence covers ECHO's code, not the datasets. Only RAVDESS, TESS, CaFE, PAVOQUE and nEMO are limited to non-commercial use. Cite the authors of the datasets you use. Most emotion datasets come from [CAMEO](https://huggingface.co/datasets/amu-cai/CAMEO), a collection with the same form for all of them.
