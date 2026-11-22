"""Video -> predicted brain response with TRIBE v2."""
from pathlib import Path

import numpy as np
import pandas as pd

VIDEO_TYPES = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
MODES = ("visual", "visual+audio", "all")


def get_events(model, video, mode):
    """Build the model input for one video.

    visual        video frames only
    visual+audio  frames and the audio track
    all           frames, audio and speech as text (needs Llama 3.2 access)
    """
    if mode == "all":
        return model.get_events_dataframe(video_path=str(video))
    event = pd.DataFrame([{"type": "Video", "filepath": str(video), "start": 0,
                           "timeline": "default", "subject": "default"}])
    if mode == "visual+audio":
        from tribev2.demo_utils import get_audio_and_text_events

        return get_audio_and_text_events(event, audio_only=True)
    # Visual only. Same steps as TRIBE's own pipeline minus audio extraction.
    from neuralset.events.transforms import ChunkEvents
    from neuralset.events.utils import standardize_events

    chunk = ChunkEvents(event_type_to_chunk="Video", max_duration=60, min_duration=30)
    return standardize_events(chunk(standardize_events(event)))


def find_videos(folder="data/videos"):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_TYPES)


def predict_videos(video_paths=None, mode="visual", out_dir="outputs/preds", cache="cache"):
    """Per video, save preds (T, 20484) + times as .npz and a per-second summary CSV.

    Videos that already have an .npz are skipped.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = [Path(v) for v in video_paths] if video_paths else find_videos()
    todo = [v for v in videos if not (out_dir / f"{v.stem}.npz").exists()]
    if not todo:
        print("Nothing to do. No new videos in data/videos.")
        return

    from tribev2 import TribeModel  # heavy import, kept local

    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=cache)
    for video in todo:
        events = get_events(model, video, mode)
        print(video.name, "inputs:", sorted(events["type"].unique()))
        preds, segments = model.predict(events=events)
        # Predictions are already shifted 5 s to cancel the hemodynamic lag,
        # so times are stimulus times and line up with the labels directly.
        times = np.array(
            [getattr(s, "start", i) for i, s in enumerate(segments)], dtype=float
        )
        np.savez_compressed(
            out_dir / f"{video.stem}.npz", preds=preds.astype(np.float32), times=times
        )
        pd.DataFrame(
            {
                "second": times,
                "mean_signal": preds.mean(1),
                "mean_abs_signal": np.abs(preds).mean(1),
            }
        ).to_csv(out_dir / f"{video.stem}_signal.csv", index=False)
        print(f"{video.name}: {preds.shape}")
