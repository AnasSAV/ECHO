# User guide

What each part of ECHO shows, and how to read it. To get it running first, see [Installation](INSTALLATION.md).

- [Find your way around](#find-your-way-around)
- [The nine tabs](#the-nine-tabs)
- [What the measures mean](#what-the-measures-mean)
- [Labels for your own datasets](#labels-for-your-own-datasets)
- [Your own model](#your-own-model)
- [Results by group](#results-by-group)
- [What the model has learned](#what-the-model-has-learned)
- [Speaker identification](#speaker-identification)
- [The assistant](#the-assistant)
- [Save and share](#save-and-share)

## Find your way around

![The page with the plot of a dataset, the timeline of a clip, the file table and the selected clip](screenshots/timeline-light.webp)

Choose a model and a dataset at the top. Then the page has four parts:

- **Audio Embeddings** (left) places clips that the model finds similar close together, in 2D or 3D. Colour the points by emotion, speaker, duration or any other column to see what they have in common, and click one to open it.
- **The tabs** (middle) explain the selected clip, or score the model on the dataset.
- **Audio Dataset** (below) lists the files. Search and sort them, predict many at once, or show only the wrong ones.
- **Selected Clip** (right) has the prediction, the comparison with the right answer, and the player.

To use your own audio, choose *Upload* or *Record*, or drop files anywhere on the page. WAV, MP3, M4A and FLAC work. The question mark at the top right starts a tour, and every chart has a "How to read this" note.

## The nine tabs

| Tab | What it answers |
| --- | --- |
| **Timeline** | What is heard, what is written, what mattered and where the model looked, moment by moment. Click to play from there |
| **Saliency** | Which parts of the audio the transcript, a single word or an emotion depends on. Choose between gradients, Grad-CAM, Integrated Gradients, GradientSHAP and LIME. The check below it silences what the explanation calls important, to see whether the prediction really depends on it |
| **Attention** | Which words, or which moments, each layer and head of the model looks at |
| **Perturbation** | What the model says after you add noise, mask time or frequencies, or change pitch or speed |
| **Robustness** | How the prediction changes as noise, pitch or speed changes step by step, for one file or a sample of the dataset |
| **Compare** | Two models side by side, on one file and on the whole dataset |
| **Results** | Word error rate or accuracy, the confusion matrix, [results by group](#results-by-group) and the worst files first. **Report (PDF)** opens a page to print or save |
| **Layers** | [What the model has learned](#what-the-model-has-learned) after each of its layers |
| **Voices** | [Whether two clips are of the same person](#speaker-identification), and which clips have the same voice |

Click a word of a transcript to hear it, to see what it is based on, and to find its row in the attention matrix.

## What the measures mean

- **Word error rate**: the words that a transcript gets wrong, leaves out or adds, divided by the number of words that were really said. Lower is better. It exceeds 100% if there are more mistakes than words, which happens when a model adds many words that nobody said, or repeats itself
- **Accuracy**: the share of clips for which the model names the emotion that the dataset gives. Higher is better. Compare it with the accuracy of always guessing the most common emotion
- **Confidence**: how sure the model is of its answer. A model is too sure of itself if its confidence is higher, on average, than its accuracy
- **On new recordings** a model usually does worse than on a dataset it was trained on. To know how well it works for yours, upload some of them with labels

## Labels for your own datasets

Under *Manage Datasets*, add a CSV file (up to 5 MB) to a dataset to have predictions scored against it. It needs a header with `filename` and at least one of `text` (what is said) and `emotion`; other columns, such as `speaker`, `gender` or `accent`, can colour the plot and split the results into groups:

```csv
filename,text,emotion,speaker
clip1.wav,It's eleven o'clock,angry,anna
clip2.wav,I'm on my way to the meeting,neutral,ben
```

## Your own model

*Own model* takes the name of a model on Hugging Face (`owner/name`) or the link to it. Everything in ECHO works with it as with the built-in models. It can be

- a Whisper model for transcription, such as one you fine-tuned
- an emotion classifier based on Wav2Vec2, HuBERT or WavLM

The repository needs the weights as `model.safetensors`, and the files of the processor. Recent versions of Transformers write both: `model.push_to_hub("you/name")` and `processor.push_to_hub("you/name")`.

**What the server keeps:** nothing on disk. The files are deleted as soon as the model is in memory. Without use it leaves the memory after an hour, and is downloaded again when you come back to it. Each user can have one model at a time. Only you can use it, and its results are deleted when you remove or replace it, or once they haven't been used for a day.

**Private models** need a [token](https://huggingface.co/settings/tokens). Make one that can only read this model. It is held in memory while the model is on the server, isn't written to disk or to the log, and is sent to nobody but Hugging Face. As it travels to the ECHO server first, enter it only if you trust that server and reach it over HTTPS.

**Safety:** other weight formats can contain programs, so only `safetensors` is accepted, and no code from a repository is downloaded or run.

## Results by group

![Word error rates of Whisper Base by the length of the clip, with their ranges](screenshots/groups.webp)

*Results* can be split by any column of the dataset that puts its files into a few groups, and by clip length. Numbers such as ages are put into ranges.

- The line around each value is its 95% range: where the value would probably be with more speakers and files like these.
- A group is called better or worse only if it differs from all other files by more than chance explains. The more groups a split has, the larger the difference has to be, so that comparing many groups doesn't turn up differences by accident
- Clips of the same speaker resemble each other, so the ranges depend on the number of speakers rather than clips, if the dataset has a `speaker` column. Without one, each file counts as its own speaker and the ranges can be too narrow
- For transcripts, a file counts at most as many errors as it has words. Otherwise the few files in which a model repeats itself would decide the result of their group

A difference between groups doesn't say what causes it: speakers with one accent may also have worse microphones or shorter clips.

## What the model has learned

![A map of what can be read from each layer of WavLM, and a chart for emotion](screenshots/layers.webp)

*Layers* shows, for each layer of the model, how well the columns of the dataset (emotion, speaker, accent and so on) and the length, loudness and pitch of a clip can be read from what the layer gives out. A simple classifier is trained on some of the clips for that and tested on the others. WavLM on 600 clips of CREMA-D, for example, tells which of 91 speakers is heard for 79% of the clips in layer 6 but for far fewer in its last layer, while emotions are clearest in between.

- The classifier is tested on speakers it hasn't heard, if the dataset has a `speaker` column. Only to recognise the speakers themselves does it need to have heard them. Without the column the scores can be too good
- The same is done with shuffled labels, to see how far chance gets. What isn't better stays empty; about one in twenty properties that mean nothing will still look as if they were known
- Emotions differ in loudness and pitch, so the chart of a property also shows how far length, loudness and pitch get without the model
- At least 50 clips are needed. More clips give better scores and narrower ranges, so compare models on the same number of clips

That something can be read from a layer doesn't mean that the model uses it for its answer.

## Speaker identification

![Two clips that are probably of the same person, and the clips with the most similar voices](screenshots/voices.webp)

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

## The assistant

The round button at the bottom right opens a chat about what is on screen. Drag the window's left or top edge, or its corner, to resize it; a double click brings back the usual size. The button is only there on servers that [run one](DEPLOYMENT.md#the-assistant).

![The assistant answers a question about results by accent, with its source](screenshots/assistant.webp)

Ask how good a model is, whether a difference between groups is real, why a clip was misheard, or how to read a chart. The assistant looks up the results in ECHO, and can compute what is missing for a clip, such as its saliency or how it holds up against noise. It only reads: it can't start work on a whole dataset, change or delete anything.

To talk about a particular chart, list or result, choose it:

- Click **Ask** next to it on the page: the plot of the dataset, the timeline, attention, saliency, results, groups, the list of files, a prediction, voices and so on
- Or click **Add a chart or result** in the chat. It lists everything that is on the page now, and what the other tabs have for the same model, dataset and clip

Choose several to compare them. What you chose stays for the next questions until you remove it, or choose something else after a question. The assistant gets the numbers behind a chart and not a picture of it, so it doesn't have to guess them. Only ECHO's own charts and results can be added, no files from your computer; upload recordings with **Upload** at the top.

**How far to trust it:** the numbers in square brackets lead to the sources of an answer; click one to see the original. Every number in an answer is compared with the sources. If one is in none of them, the assistant has to correct itself, and if it stays, you are told. That finds numbers that were made up, but not a right number in the wrong place or a wrong explanation, so check what matters. Of 113 [questions with known answers](../Backend/scripts/check_assistant.py) it gets 106 to 110 right; the same question can come out differently the next time. Most of these questions were also used to improve it, so expect somewhat less from your own. What goes wrong most often is a wrong conclusion from right numbers, or a side remark that no source supports.

**Privacy:** the language model runs on the ECHO server. Questions, charts and answers aren't sent to other companies, stored or logged. The conversation is gone when you close or reload the page.

## Save and share

The address of the page always describes what is on screen, so it can be copied as it is. *Views* also saves views in your browser. Links can't include your own uploads and datasets, which belong to your browser session.

Charts, the plot and the file table can be saved as PNG or CSV.
