# Urban Perception

Which elements of a street drive the most brain response.

![Predicted brain response, street view, live share of view and scene labels for one city walk](docs/preview.gif)

A street video goes through Meta's TRIBE v2, which predicts the fMRI response of an average viewer for every second. The same video is labeled frame by frame with the share of view of each class (tree leaves, cars, pedestrians, building facade and so on). A linear model then ranks the classes by how much predicted cortical signal each one explains.

## Quick start on Colab

No local GPU needed.

1. Fork this repo.
2. Add videos to `data/videos` and the matching `<video>_shares.csv` from the labeling skill to `data/labels`.
3. Open `colab.ipynb` in Colab at `https://colab.research.google.com/github/YOUR_USERNAME/Urban_perception/blob/main/colab.ipynb`.
4. Set the runtime to GPU, set `REPO` in the first cell and run all cells.

To push results back to your fork, add a Colab secret named `GH_TOKEN` holding a GitHub token with Contents read and write on that repo. Without it the notebook still runs and you download `outputs/` by hand.

## Run locally

Needs Python 3.11+ and an NVIDIA GPU for the predict step.

```
pip install -r requirements.txt
python run.py predict
python run.py analyze
python -m pytest tests
```

`predict` takes `--mode visual` (default, frames only), `visual+audio` or `all`. `all` adds speech as text and needs Hugging Face access to `meta-llama/Llama-3.2-3B`.

## Structure

```
colab.ipynb            runs the pipeline on Colab and pushes results
run.py                 command line entry
urban_perception/
  predict.py           video to predicted brain signal
  analyze.py           aligns labels, fits the regressions, ranks labels
tests/                 synthetic check of the ranking
data/videos/           input videos, under 100 MB each
data/labels/           labels per video, from the skill or by hand
outputs/               results, created by the pipeline
skills/                the Claude skill used to label the videos
```

## Labels

Labels go in `data/labels`, named after the video. The first file found in this order is used.

| File | Source | Content |
| --- | --- | --- |
| `<video>_shares.csv` | the video-scene-labeling skill | One row per frame with `frame`, `time_s` and the share of view of each class in percent |
| `<video>_labels.csv` | the same skill | One row per region per frame. Shares are rebuilt by summing `share_pct` per class and frame |
| `<video>.csv` | written by hand | Intervals with columns `start,end,label` in seconds |

Labels and video are matched by time in seconds, so their frame rates may differ.

With shares, each class is a continuous input, so the result reads as signal change per increase in that class's share of view. The `Unclassified` column is ignored. Classes that never change in the video are dropped.

Give TRIBE v2 the original video in `data/videos`, not the segmented one with coloured masks.

## Labeling skill

`skills/video-scene-labeling` is the Claude skill used to label the videos. Claude hand-labels keyframes, then scripts track the labels through the clip and export a labelled video, a per-region `labels.csv` and a share-of-view `shares.csv`. To install it, zip the `video-scene-labeling` folder, rename the zip to `video-scene-labeling.skill` and add it to Claude. Its own instructions are in `SKILL.md`.

## Outputs

| File | Content |
| --- | --- |
| `outputs/preds/<video>.npz` | Full prediction, seconds x 20484 cortical vertices |
| `outputs/preds/<video>_signal.csv` | Mean signal per second |
| `outputs/label_ranking.csv` and `.png` | Labels ranked by signal strength |
| `outputs/betas.npz` | One cortical map per label |

## Reading the ranking

| Column | Meaning |
| --- | --- |
| strength | Mean absolute effect of the label over the cortex. Signal change in standard deviations for a one standard deviation increase of the label, other labels held constant. The ranking key. |
| net | Mean signed effect. Positive is net activation, negative is net suppression. |
| p_value | Chance of that strength under a circular time shift of the labels. |
| mean_pct | Average share of view of the label in percent. For interval labels, percent of time on screen. |

Shares of view sum to 100, so the classes are not independent. The model uses ridge regression to stay stable, which shrinks the effects slightly.

## Limits

The signal is a model prediction for an average subject, not measured brain data. It shows what the model expects a brain to do.

The model sees 16 fps at 256 px and outputs one value per second, so labels shorter than a few seconds blur together.

In visual mode the values for auditory and language regions carry little meaning.

Labels that always appear together cannot be separated. Vary the footage.

## License

TRIBE v2 is CC BY-NC 4.0, so this pipeline can only be used for non-commercial research.
