# reports/phase5/

Phase 5, Track B: frozen pretrained streams on the person, on the same 9 folds as Track A
(`data/splits_v3.json`). Unzip `phase5_reports.zip` (Output tab of the saved Phase 5 notebook
version) here.

Streams: `vjepa2__gray|rgb|shop`, `videomae__gray|rgb|shop` (encoder tokens of the person tube in
grayscale, in colour, and of the empty shop through the same windows: the control), `pose`
(YOLO26-pose skeletons), and two shortcut baselines, `brightness` and `clock_time`.
Heads: `linear`, `attentive` (encoders), `linear`, `posenet` (pose); two fusions fixed in advance.

Read in this order:
1. The controls: every `*__shop` row should sit inside the chance band (about 0.44-0.56).
2. `by_recording.csv`: ROC-AUC of each normal recording against the shoplifting clips of its
   fold. **R06 is the only afternoon normal recording: its column is the time-matched test.**
   Compare with `clock_time` (high on the morning recordings, low on R06) and with Track A (0.57).
3. `fold_summary.csv`: the 9-fold ROC-AUC (mean, std, min, max, folds above 0.5); no confidence
   interval, because the folds reuse the same 7 recordings.
4. `vs_track_a.csv`: difference from Track A fold by fold.

Also: `folds.csv` (every fold with its pair), `fold_auc.png`, `streams.png` (what each stream
sees on one clip, with the skeleton), `predictions.csv` (every test logit), `phase5_report.json`.
The extracted features stay in the notebook output (`features/`), for Phase 6.
