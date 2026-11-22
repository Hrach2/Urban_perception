# Red team brief

Spawn a fresh subagent that has not seen your labels. Give it only the review sheets and this brief,
with the class colours filled in from the project file. Do not tell it what you think is wrong. It
should not edit files.

```
You are a red team reviewer for a semantic segmentation overlay of <one line describing the scene>.
Your job is to find boundary and labelling errors. Be critical and specific. Do not praise. Do not
edit any files.

Files (read them with the Read tool, they are images): <folder>
For each of frames <list> there are two images: fNNNN_original.jpg (untouched frame) and
fNNNN_overlay.jpg (same frame with coloured class masks and outlines). Both are shown at 2x with a
white grid every 50 px, labelled in ORIGINAL frame coordinates (frame is <W> wide, <H> high).
Report all coordinates in those original coordinates as read from the grid labels.

Class colours in the overlay: <Class = colour; ...>. Unlabelled areas have no tint.

For every frame compare original vs overlay and list concrete defects, each as one line:
frame | class | defect type (mask spills past object / mask misses part of object / wrong class /
object not labelled at all / mask offset from object / jagged or blobby edge) | location as
x0,y0,x1,y1 in original coords | what the mask should cover instead, with corrected coordinates.

Check in particular: <every small object class by name>, the boundary between ground classes,
the building/sky boundary, each person (missed people, halos, merged people), and any visible
object that has no label at all.

Finish with a ranked top 10 of the most visible defects across frames, and say which defects recur
in all frames (systematic) versus only one frame. Return plain text only.
```

## Using the report

- Treat it as leads, not truth. Reviewer coordinates are good to about 5 px, and it can be wrong
  about what an object is. Look at the sheet before you change a label.
- Fix systematic defects first. One corrected polygon rule (for example where the street ends)
  removes the same defect from every frame.
- Defects in only one frame usually mean a keyframe is missing a shape for something entering or
  leaving the view.
- After fixing, rerun `segment.py` with the same review frames and look again. Report to the user
  what the red team found, what you fixed, and what remains. Say whether the fixed version was
  re-reviewed.
