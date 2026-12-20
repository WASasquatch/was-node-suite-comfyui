# Beat This!, vendored

The beat and downbeat tracker of **Beat This! Accurate Beat Tracking Without DBN Postprocessing**
(Francesco Foscarin, Jan Schlüter and Gerhard Widmer, ISMIR 2024): a log mel front end, three
frequency and time partial transformer blocks, a six-layer rotary transformer and a summed beat and
downbeat head, read out by peak picking with no dynamic Bayesian network.

- Upstream: <https://github.com/CPJKU/beat_this>
- Taken at commit `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`
- Licence: MIT, Copyright (c) 2024 Institute of Computational Perception, JKU Linz, retained
  verbatim in `LICENSE` beside this file. Upstream's transformer is adapted from Phil Wang's
  BS-RoFormer, also MIT.
- Weights: upstream's `final0` and `small0` checkpoints, MIT, converted to safetensors with every
  tensor unchanged and published at
  <https://huggingface.co/WAS/was-node-suite-weights/tree/main/beat_tracking>.

**No weights are bundled.** They are fetched from Hugging Face or placed by hand in
`ComfyUI/models/beat_tracking`.

## Files taken from upstream

| File | Upstream path | Changed |
|---|---|---|
| `model.py` | `beat_this/model/beat_tracker.py`, `beat_this/model/roformer.py`, `beat_this/preprocessing.py`, `beat_this/inference.py`, `beat_this/model/postprocessor.py` | yes, below |

## Changes

- The five upstream files are merged into one module holding the network, the spectrogram,
  chunked inference and the minimal postprocessor. Module and parameter names are unchanged, so
  upstream state dicts load as they are.
- `einops` rearrangements are written as `reshape` and `permute`.
- `rotary-embedding-torch` is replaced by an inline interleaved rotary embedding computing the same
  frequencies, which upstream stored as a fixed parameter; those copies are not read.
- The torchaudio mel spectrogram is written in plain torch with the same window, filterbank and
  frame-length normalisation.
- Resampling to 22050 Hz is left to the caller.
- Dropout layers are kept at rate 0, and the madmom DBN postprocessor and the training code are
  left out.
