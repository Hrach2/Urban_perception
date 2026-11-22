# Project file and labelling rules

## Project file

```json
{
 "video": "walk.mp4",            // path, relative to the project file or absolute
 "crop": [0, 0, 854, 480],       // x, y, w, h of the panel to label; omit for the full frame
 "start_frame": 0, "frames": 180, // which part of the video
 "keyframe_step": 30,            // frames between keyframe sheets; default is half a second
 "below": true,                  // keep the rest of the source frame under the labelled panel
 "classes": [ {"name": "Bollards", "color": [170,255,0], "layer": 25,
               "grabcut": true, "flow_sigma": 3, "keep_raw": false, "extend_down": 6, "tags": 1} ],
 "auto": { "sky":    {"class": "Sky", "mode": "dark", "max_y": 0.62, "max_gray": 60},
           "people": {"class": "Pedestrians"} },
 "keyframes": { "0": { "Bollards": [[504,331,513,357], [[559,338],[572,338],[572,375],[559,375]]] } }
}
```

Remove the comments in a real file. A shape is either a box `[x0,y0,x1,y1]` or a polygon
`[[x,y],...]`, in pixels of the cropped panel.

Class fields:

- `layer` decides who wins where classes overlap. Higher is drawn later. Put big background regions
  low (building 0, ground 1 to 3), parts of buildings in the middle (glass, signage, columns 10+),
  free-standing objects above them (20+), and people on top (40).
- `grabcut: true` tightens each shape to the object's silhouette. Use it for compact objects that
  contrast with their surroundings: umbrellas, pots, bollards, columns, cars, distant people. Leave
  it off for regions (ground, facades, glass, seating areas), for flat glowing things (signs,
  screens), and for anything thin and branching. It falls back to your shape when the cut is
  implausible.
- `flow_sigma` is how much the motion field is smoothed when tracking. Use 6 for large far regions,
  3 to 4 for objects, 2 for people who move on their own.
- `keep_raw: true` protects a class from the edge-snapping step. Use it for thin or low-contrast
  things that would otherwise be eaten by their neighbours (palm trunks, poles, dark-on-dark).
- `extend_down` adds pixels to the bottom of each shape. Labels on thin posts tend to stop short.
- `tags` is how many name tags the overlay may place for this class (default 1).

`auto.sky` fills unlabelled, smooth pixels in the upper `max_y` fraction of the frame. Use
`"mode": "dark"` with `max_gray` at night and `"mode": "bright"` with `min_gray` by day. Sky is
only assigned where nothing else is labelled, so label the buildings fully first.

`auto.split` is used by `scripts/split.py`. It is a list of rules
`{"from": [classes], "to": class, "rule": "sky" | "wood" | "bare"}`. `sky` takes bluish bright
pixels, `wood` takes brown or dark grey pieces of at least `min_area` px and keeps hand-drawn trunk
shapes minus the leaves in front of them, `bare` takes non-green pixels (soil, mulch, gravel under
planting). The colour tests assume daylight or dusk. At night skip `sky` and `wood`. Thin branches
and trunks in deep shade are missed, and dry brown leaves can be taken as wood or soil.

`auto.lights` is used by `scripts/lights.py`, not by `segment.py`. Fields: `class`, `max_y` (upper
fraction of the frame to search, default 0.56), `spot` (largest light diameter in px, default 17),
`min_contrast` (default 40, raise at night when everything glows), `min_warm` (red minus blue,
default 25, set 0 for cool white or coloured bulbs), `grow` (px of glow to include, default 5) and
`protect` (class names lights may not overwrite, for example pedestrians). Tune on a 480 px wide
working copy; scale `spot` and `grow` with resolution.

A class that appears in a keyframe with an empty list means "not present here". A class missing
from a keyframe means "no information", and that keyframe is skipped for that class.

## How to label so tracking holds

These come from a red-team review that found about 90 defects in a first pass.

- **Read coordinates off the grid, do not estimate.** Bright lines are every 100 px, grey every 25.
  Each sheet is split into a top and bottom half so the numbers stay readable.
- **Large far regions need a keyframe every second. Near and small objects need one every half
  second.** Near objects move fast across the frame and tracking drifts.
- **Use the same real-world boundary in every keyframe.** The street edge is the line through the
  bases of the bollards or kerb, not a line that looks about right. Inconsistent boundaries between
  keyframes are the main cause of regions that swell and shrink.
- **Objects entering or leaving the frame need a shape at the edge** in the keyframe where they
  are partly visible, even a sliver. Otherwise they vanish halfway between keyframes.
- **Label a class in every keyframe where it is visible, from the first one.** A class that starts
  in keyframe 3 pops into the video mid-clip.
- **Fill the gaps.** Unlabelled holes between two regions are very visible. Extend the background
  region under foreground objects and let `layer` sort it out. Make the ground polygon cover the
  whole bottom of the frame and let planters and objects sit on top.
- **Labels on thin things should include the base.** Posts, trunks and poles are usually cut short.
- **Count the people.** Label each far pedestrian as its own box. One box around a group becomes
  one blob.
- **Check the gaps between keyframes, not the keyframes.** Keyframes always look right.

## Outputs

- `work/CM.npy`: frames x H x W, uint8, class index in `classes` order, 255 for unclassified.
- `work/shares.csv`: one row per frame, percent of the view per class plus Unclassified.
- `work/review/fNNNN_original.jpg` and `_overlay.jpg`: paired sheets at 2x with a 50 px grid.
- `work/labels.csv` and `work/keyframes.csv`: written by `export_labels.py`. One row per connected
  region per frame (class, area, box, centroid, outline polygon) and one row per hand-drawn shape.
- `work/masks.npz`: tracked masks per class before stacking, rebuilt when the project file changes.
