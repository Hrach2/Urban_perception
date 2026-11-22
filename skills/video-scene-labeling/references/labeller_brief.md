# Keyframe labelling brief (template)

Copy this file into the sheets folder as `BRIEF.md` and fill the three placeholders: `{DIR_FILETOOLS}` (the
folder path as the Read and Write tools see it), `{DIR_SHELL}` (the same folder as the shell sees it) and
`{SIZE}` (frame width x height from meta.json, for example 256x256). Adjust the class list if the project
does not use `assets/street_classes.json`. Each labeller is then told only: read BRIEF.md, your frames are
..., your output file is labels_NN.json.

---

You are hand-labelling keyframes of a street walking video for semantic segmentation. No ML model is available: you look at each image and write polygons. Your output feeds an optical-flow tracker, so consistent, complete shapes matter more than fine detail.

## Files
Folder for the Read and Write tools: `{DIR_FILETOOLS}`
The same folder in the shell: `{DIR_SHELL}`

- `kNNNN.jpg`: keyframe sheet for frame NNNN (4 digits, zero padded). The real frame is {SIZE} px, shown enlarged with a coordinate grid. Bright yellow lines every 50 px, grey lines every 25 px, numbers are ORIGINAL pixel coordinates. x runs right, y runs down. Read coordinates off the grid.
- `labels_PILOT.json` (if present): a finished example by another labeller. Skim it for the exact format. Do not copy its shapes.
- `check.py` usage is given below.

## Output
Write ONE JSON file with the name given in your task, in that folder: `{"<frame>": {...}, ...}` with frame numbers as strings without zero padding. Each frame maps EVERY class name below to a list of shapes. Use `[]` when the class is not visible in that frame (the key must still be present). A shape is a box `[x0,y0,x1,y1]` or a polygon `[[x,y],[x,y],...]` in original pixels, integers, inside the frame.

Classes (exact names) in stacking order. Where shapes overlap, a class later in this list is drawn ON TOP of earlier ones:
1. "Tree leaves": all tree canopy and foliage masses, including small sky gaps seen through leaves, and thin bare branches.
2. "Sky": open sky areas (not tiny gaps between leaves).
3. "Building facade": buildings near and far, shopfronts, windows, balconies.
4. "Pedestrian area": sidewalks, paved walking surfaces, plazas, steps.
5. "Street": road surface for vehicles, including zebra crossings and parking bays.
6. "Bushes": hedges, shrubs, planted beds, grass, climbing plants. Bare dirt verges with no paving also go here.
7. "Walls and fences": low walls, retaining walls, planter edges, kerb stones, fences, railings, gates.
8. "Tree trunks": tree trunks and thick main limbs only. Pipes and poles are NOT trunks.
9. "Awning": awnings and canopies over shopfronts.
10. "Signage": shop signs, traffic signs, billboards, posters, flags.
11. "Street furniture": poles, lamp posts, bollards, bins, benches, kiosks, pots, AC units, utility boxes, pipes, parked bicycles and scooters, monuments.
12. "Cafe seating": outdoor tables, chairs, cafe terraces.
13. "Cars": every vehicle including motorbikes, parked or moving. One shape per vehicle where you can separate them.
14. "Pedestrians": every person. One box per person, even far ones.

## Rules that make tracking work
- Cover the whole frame, aim for under 3% unlabelled. Draw big background shapes generously and let objects sit on top. Ground polygons should run to the bottom and side edges of the frame, and background shapes should extend UNDER foreground objects so no gaps appear.
- Two stacking traps. (a) Building facade is drawn ABOVE Tree leaves and Sky, so where foliage hangs in front of a building, cut the facade polygon back around the foliage. (b) Street is drawn ABOVE Pedestrian area, so trace the street polygon to the kerb line, do not make it a generous box. Likewise Bushes and Walls sit above both ground classes, so trace their real outline.
- 4 to 14 points per polygon is enough. Follow the true outline of big things (building edges, kerb lines, car silhouettes) to within about 3 px.
- Objects partly cut by the frame edge still get a shape reaching the edge.
- Thin things (poles, trunks): include the base, make them at least 3 px wide.
- Your frames are consecutive, one keyframe step apart. The camera walks and sometimes pans quickly. Label in order. When an object or boundary appears in neighbouring frames, keep the same class and use the same real-world line (the same kerb, the same wall top) each time.
- If unsure between two classes, pick the dominant one. Do not invent classes.

## Check your work (required)
After writing the file run `python3 {DIR_SHELL}/check.py {DIR_SHELL}/<your file>`.
Fix every ERROR and any WARNING about unlabelled area (it only prints when over 3%). Then Read EVERY preview `prev/pNNNN.jpg` (colour overlay, red = unlabelled) and compare with what is really there. Fix shapes that are clearly misplaced, missing objects (especially cars and people), and red areas, then rerun check.py once. One correction round is enough.

## Report back
Reply in at most 6 lines: the output file name, the final check.py summary line, which previews you did not view, and any frames where the scene was hard or the labels are a guess. Do not paste the JSON.
