# image_enhance_vectors

Low-resolution learned edges, refined to full resolution by vectors, over eeye's enhanced picture. The idea, the
arms and the metrics are in [`docs/PLAN.md`](docs/PLAN.md).

```sh
make -C native                  # build ee_vis (eeye's correction, copied in: native/PROVENANCE.md)
uv run pytest -q
uv run image-enhance-vectors synth --out data/synth-dev --split dev --n 200   # synthetic scenes with exact edge truth
```

`synth` writes, per scene `sNNNNNNN`: the camera's frame (`.png`), the scene without water (`_clean.png`), the
degraded scene before noise (`_water.png`), the edge truth (`_truth.npz`) and the scene's parameters (`.json`); and
for the set, `provenance.json` (argv, parameters, commit, versions), `run.log` and `DONE`. It writes into
`OUT.tmp` and renames it at the end. Scoring is in `src/image_enhance_vectors/metrics.py`.

No licence chosen yet. The copied electric-eye files in `native/vendor/electric-eye/` carry their own MIT licence.
