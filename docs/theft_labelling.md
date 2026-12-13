# Marking the theft moment

**Goal.** For every shoplifting clip, record *when* the theft happens. A model then learns
"theft moment vs. the rest of the same clip": same person, same time, same place, so the
time-of-day and actor shortcuts that broke every clip-level model (Phase 6) cancel out.

**Time.** About 324 clips × 30–45 s ≈ 3–4 hours. Stop whenever you like: every decision is
saved at once, and the window reopens at the first clip without a label.

## Start the window

```bash
pip install opencv-python pandas          # once, if they are missing
python tools/label_theft.py --videos "E:\Cellula Technologies\P3\Shop DataSet" --labeller MO
```

`--videos` is the folder that contains `shop lifters/`. The 280 development clips come first
(in clock order), then the 44 stress-test clips. Labels go to `data/theft_times.csv`.

## What counts as the theft

One **event** = one item taken and hidden.

- **START**: the first frame where the hand reaches for the item that will be stolen
  (the hand moves to the shelf or product with intent: touching, grasping, lifting it).
- **END**: the first frame where the item is out of sight (in a pocket, bag, sleeve or
  clothing) *and* the hand has come back away from the body.
- Handling an item and **putting it back** is not theft: do not mark it.
- **Two items at different moments** → two events. Two items in one continuous movement → one event.
- When in doubt about the exact frame, be generous by a few frames rather than cut the action:
  ± 0.2 s does not matter, missing half the action does.

## The three decisions

| Key | Status | When |
|---|---|---|
| `t` / Enter | **theft** | you marked at least one event (`1` start, `2` end) |
| `n` | **no theft visible** | you watched the whole clip and no taking-and-hiding happens on screen (it may be off camera, behind the column, or not staged) |
| `u` | **unclear** | something may happen but you cannot tell what or when (person too small, hands hidden) |

`no theft visible` and `unclear` are useful information, not failures: those clips are left
out of the theft-moment training instead of being labelled wrongly.

## Fast workflow per clip

1. `space` to watch it once at 1× (or `w` for 2×).
2. When the hand goes for the item: `space` to pause, `z` / `x` to step frame by frame back to
   the first frame of the reach, `1`.
3. Step forward to the frame where the item is hidden and the hand is back, `2`. The event
   turns red on the timeline.
4. More thefts in the clip? Repeat 2–3. Then `t` (or Enter) to save and go to the next clip.

`r` removes the last event, `b` goes back to the previous clip (its saved events reappear and can
be edited, then saved again), `h` shows every key, `q` quits.

## Afterwards

Commit and push `data/theft_times.csv` (it is small; you can also push it part-way). The next
step checks it (`shoplift_core.labeling.validate`): any event outside its clip, overlapping
events, or an event shorter than 0.2 s is reported before training.
