# symphony

Solo-piano music generation in PyTorch, in two separable modes. Token mode: LSTM and RoPE Transformer
language models over an event tokenizer, trained on MAESTRO v3 MIDI, plus RL fine-tuning with a
music-theory reward. Audio mode (`src/symphony/audio/`): a flow-matching Transformer over neural-codec
latents that generates waveforms, optionally conditioned on a piano-roll. See README.md.

## Commands

```bash
uv sync                                   # create .venv and install (never install globally)
uv run pytest -q                          # full suite, includes the mini training tests
uv run symphony download                  # MAESTRO v3 MIDI -> data/ (gitignored)
uv run symphony train --model transformer --out runs/transformer
uv run symphony evaluate --checkpoint runs/transformer/last.pt
uv run symphony generate --checkpoint runs/transformer/last.pt --out samples
uv run symphony rl --checkpoint runs/transformer/last.pt --out runs/rl

# audio mode
uv run symphony render --midi some.mid --out outputs/audio            # MIDI/tokens -> WAV, additive synth, no model
uv run symphony train-codec --source rendered --out runs/codec        # tiny conv autoencoder (smoke runs only)
uv run symphony train-audio --source rendered --codec runs/codec/last.pt --out runs/audio
uv run symphony sample-audio --checkpoint runs/audio/last.pt --midi some.mid
uv run symphony sample-audio --checkpoint runs/audio/last.pt --token-checkpoint runs/transformer/last.pt
uv run symphony evaluate-audio --checkpoint runs/audio/last.pt
uv sync --extra audio-pretrained                                      # transformers, for --codec facebook/encodec_24khz
```

On a loaded machine run the suite as `OMP_NUM_THREADS=1 uv run pytest -q`.

## Layout

- `src/symphony/tokenizer.py`: 390-id event vocabulary, MIDI <-> notes <-> tokens
- `src/symphony/data.py`: download, official splits from the MAESTRO CSV, token cache, batching
- `src/symphony/models.py`: `LSTMModel`, `TransformerModel` (RoPE, KV cache), shared `(tokens, state)` interface
- `src/symphony/train.py`: `TrainConfig`, training loop, `evaluate`, checkpoints, `pick_device`
- `src/symphony/sample.py`: temperature / top-p sampling
- `src/symphony/metrics.py`: pitch-class entropy, note density, repetition
- `src/symphony/rewards.py`: the RL reward rules
- `src/symphony/rl.py`: `RLConfig`, REINFORCE + KL-to-prior fine-tuning
- `src/symphony/cli.py`: the `symphony` command, both modes
- `src/symphony/audio/codec.py`: `Codec` interface (wav <-> continuous latents), `TinyCodec` + `train_codec`,
  `PretrainedCodec` (EnCodec / DAC encoder output, via `transformers`, imported lazily), `load_codec`
- `src/symphony/audio/data.py`: audio loading and resampling, the three sources (`folder`, `maestro`, `rendered`),
  per-piece latent cache, `piano_roll` conditioning, batching
- `src/symphony/audio/render.py`: numpy additive synth (notes / tokens / MIDI -> waveform), `write_wav`
- `src/symphony/audio/model.py`: `FlowTransformer`, `flow_loss` (rectified flow), `sample_latents` (Euler + CFG)
- `src/symphony/audio/train.py`: `AudioConfig`, `train_audio`, EMA weights, checkpoints
- `src/symphony/audio/sample.py`: `generate`, `perform` (windowed, cross-faded), `evaluate_audio`
- `src/symphony/audio/metrics.py`: log-mel `spectral_distance`, `paired_distance`, noise baseline
- `tests/`: unit tests and mini training runs
- `_legacy/`: the original TensorFlow tutorial code, kept for reference, not installed or tested

## Conventions

- Every learning component has a mini training test that runs on CPU in seconds (`tests/test_training.py`,
  `tests/test_rl.py`, `tests/test_audio.py`). A new learner needs one too.
- The two modes stay separable. Token-mode modules never import `symphony.audio`; the audio package reuses
  `tokenizer`, `models.rotate`, `train.lr_at` / `pick_device` and the MAESTRO constants in `data`. Only `cli.py` knows both.
- The flow model sees audio only through the `Codec` interface (`encode`, `decode`, `sample_rate`, `latent_dim`,
  `hop`, `name`). Latent frame i, piano-roll frame i and samples `[i * hop, (i + 1) * hop)` are the same time span.
- Tests never need the network or the `audio-pretrained` extra: the `PretrainedCodec` test builds randomly
  initialised `transformers` models and is skipped when `transformers` is absent.
- Tests use a few real MAESTRO pieces when `data/` is present and synthetic pieces otherwise, so they pass offline.
- Config is a dataclass; CLI flags are generated from its fields (`cli.add_config_args`). Add a field, get a flag.
- Both models return `(logits, state)`; sampling and RL depend only on that interface.
- No hard-coded paths. Data lives in `data/`, runs in `runs/`, generated audio in `outputs/`; all gitignored.
- Changing the vocabulary invalidates `data/tokens/` caches and every checkpoint.
- Latent caches live in `data/latents/<codec name>/` and are keyed on the codec weights, the source file path and
  `max_seconds`; retraining a `TinyCodec` makes a new cache directory, and an audio checkpoint only works with
  the codec it was trained on (its path or model id is stored in the checkpoint config).
- Keep README.md and this file current in the same change as the code.
