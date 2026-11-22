---
name: "video-scene-labeling"
description: Label (segment) everything visible in a street, walking, drone, dashcam or site-visit video frame by frame when no segmentation model can be downloaded. Claude hand-labels keyframes by looking at them, then scripts track the labels with optical flow and render coloured masks with thin glowing outlines, with or without class name tags and a legend. Also saves a labels CSV (class, bounding box, centroid and outline polygon per region per frame), a share-of-view CSV and a reusable masks file. Handles a few seconds directly and whole videos of several minutes through a full-length workflow with parallel keyframe labellers. Use whenever the user asks to segment, label, annotate, mask or classify a video (buildings, pedestrian area, street, greenery, people, cars, street furniture, signage, lights, sky), to "write what each thing is" on a video, or wants per-category share of view from footage. Also use to restyle or red-team an existing labelling made this way.
---

# Video scene labeling

Turns a short video into a labelled video: every pixel of every frame gets a class such as
building facade, pedestrian area, street, palms, pedestrians, cars, bollards, string lights or sky.

The method exists for sandboxes that cannot download model weights. You are the labeller. You look
at a handful of keyframes, write polygons for what you see, and the scripts do the rest. It gives a
convincing, checkable result on clips of a few seconds. Long footage needs the separate full-length workflow below, which is costly. Its
shapes are only as good as your keyframe labels, so say that plainly when you deliver.

**If a real segmentation model is available, use it instead.** Check first (for example
`pip download` works for the weights host, or the user has put an ONNX or .pt file in their folder).
Write the model's output as `work/CM.npy` (frames x H x W, uint8 class index, 255 = unclassified)
with a matching `classes` list in the project file, then go straight to step 5.

## Workflow

All scripts live in `scripts/` and take a project JSON. Start from
`assets/example_project.json` (a complete, working night-time promenade example with 19 classes).
Field reference and labelling rules are in `references/labeling.md`. Read it before you label.

1. **Scope it with the user.** Which part of the frame (many videos are stacked panels, so set
   `crop`), how many seconds, and which classes. Default to a short test first (about 3 s). Each
   second of footage costs roughly two keyframes of hand labelling and 3 to 4 minutes of compute.
2. **Prep.** `python scripts/prep.py project.json` cuts the clip, computes optical flow, and writes
   enlarged, brightened keyframe sheets with a coordinate grid to `work/keyframes/`.
   If the source is phone footage (4K, 60 fps, HDR, rotated), make a small working copy first, or
   prep runs out of memory and colours look washed out. For HLG or PQ video:
   `ffmpeg -t 3 -i in.MOV -vf "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p,fps=30,scale=480:854" -an -c:v libx264 -crf 14 clip.mp4`
   (ffmpeg applies the rotation itself; swap the scale to 854:480 for landscape).
3. **Label the keyframes.** Read each sheet with the Read tool and write polygons or boxes for
   every class into `keyframes` in the project file, in original crop coordinates read off the grid.
   Start with large regions on every other keyframe, then small objects on every keyframe.
4. **People (optional).** `python scripts/people.py project.json --min-area 2200` finds the
   prominent walkers automatically. Far or small people are unreliable, so label those by hand as
   the same class with `"grabcut": true`.
5. **Segment.** `python scripts/segment.py project.json --review 15,75,135` writes `work/CM.npy`,
   `work/shares.csv`, and paired original/overlay review sheets for the frames you list. Pick review
   frames between keyframes, because that is where tracking fails.
   **Split by colour (optional).** When the user wants sky separate from leaves, trunks separate
   from the canopy, or soil separate from bushes, do not try to draw them. Label the whole tree as
   one leaves region and the whole planting bed as one bushes region, draw rough trunk shapes, add
   the extra classes, list rules under `auto.split` and run `python scripts/split.py project.json
   --preview 30,60` after segment. Look at the previews. Order is always segment, split, lights.
   **Lights (optional).** For string lights, festoon bulbs or fairy lights, do not draw polygons.
   Add a class (layer 50, `keep_raw: true`) and `"auto": {"lights": {"class": "String lights"}}`,
   then run `python scripts/lights.py project.json` after segment. It finds small warm bright
   spots in every frame and stamps them into `CM.npy` and `shares.csv`. `segment.py` rewrites
   `CM.npy`, so rerun `split.py` and `lights.py` after every segment run and before rendering. View a rendered
   frame to check that sky patches between leaves were not picked up.
6. **Look at the review sheets yourself**, fix obvious problems in the labels, and rerun step 5.
   Editing the project file invalidates the cached masks automatically.
7. **Red team the boundaries.** Hand the review sheets to a fresh subagent using the brief in
   `references/redteam.md`. It returns defects with coordinates. Fix the systematic ones first
   (they recur in every frame and usually trace to one bad polygon or a missing class), rerun, and
   tell the user what was fixed and what was left.
8. **Render.** `python scripts/overlay.py project.json out.mp4 --tags --legend`. `--tags` writes
   the class name on the segments, `--legend` adds a colour key. Leave both flags off for a clean
   video with only the coloured masks and glowing outlines, which is what users usually mean by
   "without labels". The output is made about 1024 px wide whatever the working resolution, and outline, glow and
   text sizes follow the output size. Do not force `--scale 2` on a low-resolution clip: on a
   256 px source that gives a 512 px video whose borders look twice as heavy. Set `"below": true` in
   the project to keep the rest of a stacked source frame under the labelled panel.
9. **Export the labels as tables.** Always run `python scripts/export_labels.py project.json`
   after the last segment, split and lights run. It writes two files to `work/`:
   - `labels.csv`: one row per region per frame with frame, time in seconds, class, region number,
     area in pixels, share of view, bounding box, centroid (pixels and 0 to 1 fractions) and the
     outline polygon as `x y;x y;...`.
   - `keyframes.csv`: the hand-drawn shapes exactly as labelled.
   Use `--every 5` or `--every 10` on clips longer than about 10 seconds to keep the file small.
10. **Verify and deliver.** Pull a few frames from the final file and view them. Save the video,
   `labels.csv`, `keyframes.csv` and `shares.csv` to the user's folder and present them.

## Full-length videos (minutes, not seconds)

The workflow above is for a few seconds. For a whole walk-through video use this one. It was run on a
3 min 43 s clip with 224 keyframes. Tell the user the cost before starting: about 28 parallel
labellers at roughly 80k tokens each, plus about 90 minutes of compute, and a rougher result than a
short clip. If a real segmentation model is available, use that instead.

Deliver both videos (clean and with labels), the three CSVs and the masks file unless told otherwise.

1. **Working copy.** Make a small clip of the whole video: 256 px on the short side and 15 fps is
   the size that fits the sandbox (`ffmpeg -i in.mp4 -vf "fps=15,scale=256:-2" -an -c:v libx264
   -crf 10 clip.mp4`, with the tone-mapping filter from step 2 above for HDR phone footage). Check
   free disk: allow about 0.5 MB per frame.
2. **Sheets.** `python scripts/sheets.py clip.mp4 SHEETS` writes one gridded sheet per second and
   prints chunks of 8 keyframes. `SHEETS` must be in a folder both you and subagents can read (the
   outputs folder). Copy `assets/street_classes.json` to `SHEETS/classes.json`, `scripts/check.py`
   to `SHEETS/check.py`, and `references/labeller_brief.md` to `SHEETS/BRIEF.md` with its
   placeholders filled in.
3. **Pilot.** Give one chunk to one subagent first, named `labels_PILOT.json`. Look at one of its
   previews yourself. Fix the brief if the pilot misread it. This costs one labeller and saves 27.
4. **Label in parallel.** One subagent per chunk, each told only to read `BRIEF.md`, its frame
   list and its output file name. At most 20 subagents run at once, so launch in two batches. Do
   not label the pilot's frames twice. Collect each labeller's notes on guesses and unviewed
   previews, because they go in your report to the user.
5. **Build parts.** `python scripts/fullvideo.py build SHEETS RUN` checks every keyframe is
   labelled and writes parts of about 40 seconds that share a keyframe at each join.
6. **Run each part, one stage per shell call, never two at once.**
   `python scripts/fullvideo.py part RUN N --stage prep`, then `segment`, `finish`, `clean`, `tags`.
   `finish` runs the colour split, lights and label export, keeps the class map as `RUN/cmN.npy`
   and deletes the bulky work folder. `clean` is the video with coloured masks and thin glowing
   outlines only. `tags` adds a name tag on every class and the colour legend. If `segment` times
   out, rerun it with `--from` the last frame it reported. Running two stages in parallel is
   slower in total on a two-core sandbox and has hung the workspace.
7. **Check between keyframes.** After the first part, pull three frames that are not keyframes
   from `clean0.mp4` and look at them before spending compute on the rest.
8. **Merge.** `python scripts/fullvideo.py merge RUN OUT/NAME` writes `NAME_segmented.mp4`,
   `NAME_segmented_with_labels.mp4`, `NAME_labels.csv`, `NAME_keyframes.csv`, `NAME_shares.csv`
   and `NAME_masks.npz` (the class map of every frame with the class names, so any other visual
   can be drawn later without relabelling). Delete the sheets folder from the user's outputs.
9. **Report honestly.** State the number of keyframes and labellers, which frames you viewed, and
   the known weak spots. On the first full run these were: the soil rule taking dull hedges as
   soil (report Bushes plus Soil as one planting figure unless checked), smearing during fast
   pans, class choices that shift between labellers (dirt verges, pipes), and far cars and people
   as rough boxes.

## Working within time limits

Shell calls time out after about 10 minutes, and the scripts are slow on a small sandbox (about
1.5 s per frame for segmenting, 1.3 s per frame for rendering at 2x). For anything over 3 seconds:

- `segment.py --to 0` computes only the tracked masks. Then run `--from A --to B` in chunks of
  about 150 frames. It appends to the same `CM.npy`, and writes `shares.csv` when the last chunk ends.
- `overlay.py --from A --to B` renders a part. Join parts with
  `overlay.py --concat out.mp4 part1.mp4 part2.mp4`.
- The work folder holds about 4 MB per frame at 854x480. Check free disk before long clips.

Do not kill a running script with `pkill -f <name>` from the same shell call, since the pattern
matches the shell itself.

## Telling the user what they got

The result looks authoritative, so be exact about what it is.

- Say it is hand-labelled on N keyframes and tracked in between, not model output, unless a model
  was used.
- Say which frames you actually looked at. Checking four frames is not watching the clip.
- List what is still wrong or unlabelled after the red team pass. Do not bury it.
- Say what the coordinates in `labels.csv` refer to: pixels of the working clip, origin top left.
  If the clip was cropped or resized from the source, give the size, and point to `cx_norm` and
  `cy_norm` for resolution-free positions. Polygons are outer outlines, so holes inside a region
  are not recorded.
- Shares in `shares.csv` are share of visible pixels in the camera view. They are not ground area
  and small classes are the least reliable. If the user wants to relate them to another signal
  (footfall, sales, a brain-response panel), two things side by side are a demonstration, not a
  correlation.
- If the clip must grow to full length or the numbers must be defensible, recommend a real
  segmentation model and say what file the user would need to provide.
