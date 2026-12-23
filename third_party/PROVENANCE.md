# Copied code: CNN edge-detector candidates (M3)

This repository stands alone: the two networks' model definitions are copies, not imports. They are used only by
`scripts/export_cnn.py` (a development tool, with PyTorch) to export ONNX files; nothing in the package imports
them. All files are unmodified. Change only by re-copying, and update this note when you do.

The trained weights are **not** in this repository. `scripts/export_cnn.py` downloads them from the upstream
repositories at the commits below and checks them against the hashes listed here.

## `pidinet/`: PiDiNet

- Source: https://github.com/hellozhuo/pidinet (the paper names https://github.com/zhuoinoulu/pidinet, which
  redirects there), commit `d21aa881ed9c628571636fad39acfe1fad517ebd`, copied 2026-12-23.
- Paper: Su, Liu, Yu, Hu, Liao, Tian, Pietikäinen, Liu, "Pixel Difference Networks for Efficient Edge Detection",
  arXiv:2108.07009 (read in full on 2026-12-23).
- Licence: `pidinet/LICENSE`, the MIT text under the line "It is just for research purpose, and commercial use
  should be contacted with authors first." That condition covers the code and the weights: a product needs the
  authors' consent.
- Not copied: `models/__init__.py` (it imports `hed_fps.py`, not needed here; the exporter builds the package in
  its place), `models/hed_fps.py`, `models/ops_theta.py`, training and evaluation code, data lists.

| File | sha256 |
|---|---|
| `pidinet/LICENSE` | a6a61f9c094a201639427a73c1317ce13a5412a4e49fefac33f7402ad181e09f |
| `pidinet/models/config.py` | 6c27da794ff832de01f0b6066718b4a306ac740e3252cdac96240ff3b2add827 |
| `pidinet/models/convert_pidinet.py` | 91eb119bbefab286d5ee0b71b497e20c78ef63e4f37e6b6026a61252fdb45002 |
| `pidinet/models/ops.py` | 6336de7811099bb64b54c71f8b5414a6a567a6ab961c649e1cb66fc1f70bd8eb |
| `pidinet/models/pidinet.py` | 3adc1931e74df2d6d5def463f332098efd4ee06f5183d5b80cabeebb86bf7fef |

Weights (upstream `trained_models/`, trained on BSDS500 and PASCAL VOC Context; not copied):

| File | sha256 |
|---|---|
| `table5_pidinet-tiny-l.pth` | 21b5a975737017676f240dcb7158f6874340f5541ce06ccdb900d8b353a9ab93 |
| `table5_pidinet-tiny.pth` | e32b23fff6c1cb9bd4385a1d615023346fc2e3f2f3a8db7f78cc4ce95a14730c |
| `table5_pidinet-small.pth` | 55740e3a0e6c4c3f82a921902851a86be6ad5a144db29add4ab57e1a22007f76 |
| `table5_pidinet.pth` | 80860ac267258b5f27486e0ef152a211d0b08120f62aeb185a050acc30da486c |

## `teed/`: TEED

- Source: https://github.com/xavysp/TEED, commit `40fa4b1391dc6424f88989d0ca75d5b592c8681d`, copied 2026-12-23.
- Paper: Soria, Li, Rouhani, Sappa, "Tiny and Efficient Model for the Edge Detection Generalization",
  arXiv:2308.06468 (read in full on 2026-12-23).
- Licence: MIT, `teed/LICENSE`.
- Not copied: `utils/img_processing.py` (`ted.py` imports a parameter counter from it; the exporter supplies one),
  `utils/AF/Fmish.py` and `Xmish.py` (not used by `ted.py`), training code, datasets code, the other checkpoints.
- `utils/AF/Fsmish.py` decorates its activation with `torch.jit.script`, which the PyTorch used here no longer
  has; the exporter supplies a pass-through decorator while importing it. The file is unchanged.

| File | sha256 |
|---|---|
| `teed/LICENSE` | b62889ee92d00f60fb54ccbbb3c9bb0a1cdbc10bbf779f0d715e53f9acc8733d |
| `teed/ted.py` | ded257568a4775ed08f741daa228c43f0c020f6f773a62744e7be64d8a719373 |
| `teed/utils/AF/Fsmish.py` | e100aa88b3f84b036340c7f1b09e3a805712c6ac2688728758781e0c9acddc2d |
| `teed/utils/AF/Xsmish.py` | b161f4644e682bda4cbc0985809a0f7c07ac48ae374c038358a74b7c76b2c45d |

Weights (upstream `checkpoints/BIPED/5/`, trained on BIPED, the checkpoint upstream's `main.py` loads by default;
not copied):

| File | sha256 |
|---|---|
| `5_model.pth` | 0322caf70f588355aaaf59c2bf5872b21a4b7e9f679971a7a3bb1f69b56a01ba |
