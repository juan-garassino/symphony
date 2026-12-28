# symphony

Solo-piano music generation in PyTorch, in two modes that run independently:

- **Token mode** (most of this file): language models over MIDI events, with and without reinforcement learning.
- **[Audio mode](#audio-mode)**: a flow-matching Transformer over neural-codec latents that generates waveforms,
  free-running or performing a MIDI file or the tokens the token model composed.

Token mode:

- **Data**: [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) MIDI, official train / validation / test split.
- **Tokenizer**: performance events, 390 ids: 128 `NOTE_ON`, 128 `NOTE_OFF`, 100 `TIME_SHIFT` (10 ms to 1 s),
  32 `VELOCITY` bins, `END`, `PAD`. The sustain pedal is folded into note durations.
- **Models**: a token-level LSTM baseline and a decoder-only Transformer with rotary position embeddings (RoPE),
  trained by the same loop.
- **Evaluation**: held-out loss and perplexity, plus music metrics on generated vs real excerpts.
- **RL fine-tuning**: REINFORCE with a baseline on a music-theory reward, with a KL penalty to the frozen
  pretrained model.

The original TensorFlow tutorial code is kept in `_legacy/` for reference only.

## Install

Needs Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Download the data

```bash
uv run symphony download            # 57 MB zip -> data/maestro-v3.0.0 (1276 performances)
```

The split is read from `maestro-v3.0.0.csv`: 962 train, 137 validation, 177 test. The first use of a split
tokenizes it and caches the result in `data/tokens/` (roughly a second per file).

## Train

```bash
uv run symphony train --model transformer --out runs/transformer
uv run symphony train --model lstm --n-layers 3 --out runs/lstm
```

Defaults (`TrainConfig` in `src/symphony/train.py`): 6 layers, d_model 512, 8 heads, 1024-token crops, batch 16,
100k steps of AdamW at 3e-4 with 1000 warmup steps, cosine decay and gradient clipping at 1.0. Every
`--eval-every` steps the run writes `last.pt` and appends validation loss to `history.json`. Add `--resume` to
continue from `last.pt`. The device is picked automatically (cuda, then mps, then cpu); override with `--device`.
`--max-files N` limits each split to its first N files for quick runs, `--threads N` caps CPU threads.

The full run above is meant for a GPU and has not been run yet. A laptop-sized run (about 6 minutes on 2 CPU threads):

```bash
uv run symphony train --model transformer --d-model 128 --n-layers 3 --n-heads 4 --seq-len 256 \
    --steps 1500 --warmup 100 --lr 1e-3 --eval-every 500 --eval-batches 20 --max-files 30 \
    --device cpu --threads 2 --out runs/small
```

## Evaluate

```bash
uv run symphony evaluate --checkpoint runs/transformer/last.pt --split test
```

Prints token-weighted cross-entropy (nats) and perplexity on the split, then compares generated continuations
with the real continuations of the same primers:

| metric | meaning |
| --- | --- |
| `pitch_class_entropy` | entropy in bits of the 12 pitch-class histogram (0 to 3.58) |
| `note_density` | notes per second |
| `repetition` | share of pitch-interval 4-grams that already occurred earlier in the excerpt |

## Generate

```bash
uv run symphony generate --checkpoint runs/transformer/last.pt --n 4 --length 2048 \
    --temperature 1.0 --top-p 0.95 --out samples
uv run symphony generate --checkpoint runs/transformer/last.pt --primer some.mid --primer-len 256
```

Writes `samples/sample_<i>.mid`. With `--primer` the output is the first `--primer-len` tokens of that file
followed by the model's continuation.

## RL fine-tune

```bash
uv run symphony rl --checkpoint runs/transformer/last.pt --out runs/rl
```

Each update samples continuations of primers cut from training pieces, scores them, and takes one step on

```
loss = -(R - baseline) * mean_t log pi(a_t)  +  kl_weight * mean_t KL(pi_t || pretrained_t)
```

where the baseline is a moving average of the batch reward and the pretrained model is a frozen copy of the
starting checkpoint. The KL term is what stops the policy from trading musical sense for reward.

The reward (`src/symphony/rewards.py`) is `in_key + leaps + motifs - repeats - silence`, each term in [0, 1]:

| term | rule |
| --- | --- |
| `in_key` | share of notes in the diatonic scale of the key estimated from the primer |
| `leaps` | share of melodic leaps larger than a fifth that are followed by a step back (at most a major third) in the opposite direction |
| `motifs` | share of four-note melodic motifs, transposition-invariant, heard more than once; saturates at 50% |
| `repeats` | penalty: share of 16-token windows that are exact copies of an earlier window |
| `silence` | penalty: share of the time spent in stretches of more than 2 s without a new note |

"Melody" is the skyline: the highest note of each group struck together. The command prints mean reward, the
five terms, KL to the pretrained model and validation perplexity before and after, and saves them with the
per-update history to `runs/rl/rl.json`. The fine-tuned checkpoint works with `evaluate` and `generate`.

## Results so far

Only the laptop-sized run above has been done: a 0.64M-parameter Transformer, 1500 steps on the first 30
training files, CPU. It is a smoke test of the pipeline, not a trained model.

| | value |
| --- | --- |
| validation loss / perplexity (30 files, 20 batches) | 3.019 / 20.47 |
| test loss / perplexity (10 files, 121,609 tokens) | 2.994 / 19.97 |
| pitch-class entropy, real vs generated | 2.95 vs 3.09 |
| note density, real vs generated | 11.56 vs 11.55 |
| repetition, real vs generated | 0.081 vs 0.000 |

RL fine-tune of that checkpoint (`--updates 100 --batch-size 64 --primer-len 64 --sample-len 96 --lr 1e-4
--kl-weight 0.05 --eval-samples 256`, 2.5 minutes on CPU):

| | before | after |
| --- | --- | --- |
| mean reward (256 rollouts) | 0.805 | 0.878 |
| `in_key` | 0.712 | 0.747 |
| `leaps` | 0.105 | 0.126 |
| `silence` | 0.014 | 0.002 |
| KL to pretrained, nats per token | 0 | 0.035 |
| validation perplexity | 20.47 | 21.19 |

`motifs` and `repeats` stay near zero at 96-token rollouts: the samples are too short for either to occur.

## Audio mode

The second mode generates waveforms. It lives in `src/symphony/audio/` and shares only the tokenizer, the RoPE
rotation and a few helpers with the token mode; neither mode needs the other to run.

The design is the one current open audio generators use (Stable Audio Open, MelodyFlow and similar): compress
audio to a short sequence of continuous latents with a neural codec, then train a Transformer with flow matching
to turn noise into latents.

- **Codec** (`audio/codec.py`): an interface, `encode(wav) -> latents`, `decode(latents) -> wav`, with two
  implementations. `PretrainedCodec` wraps [EnCodec](https://huggingface.co/facebook/encodec_24khz) (24 kHz mono,
  75 frames of 128 numbers per second) from `transformers` and uses the encoder output *before* quantisation,
  decoding it directly. `TinyCodec` is a 1M-parameter conv autoencoder trained here with a multi-resolution STFT
  loss; it exists for tests and CPU smoke runs and has no adversarial loss, so it sounds dull and buzzy.
- **Flow model** (`audio/model.py`): a bidirectional RoPE Transformer that predicts the velocity from noise to
  latents (rectified flow, logit-normal time sampling), sampled with Euler steps.
- **Conditioning**: optionally a piano-roll, one row per latent frame (88 held-key velocities + 88 onset
  velocities), added to the input. It is dropped for 10% of the training rows, so sampling can use
  classifier-free guidance (`--cfg-scale`). This is what lets "the token model compose and the audio model perform".
- **Data** (`audio/data.py`), three sources behind one flag:

| `--source` | audio | MIDI conditioning |
| --- | --- | --- |
| `maestro` | MAESTRO v3 recordings (real Disklavier performances) | the aligned MIDI of the same performance |
| `folder` | any folder of wav / flac / mp3 / ogg (`--audio-dir`), last tenth of the files held out | none: unconditional model |
| `rendered` | MAESTRO MIDI played by the built-in additive synth | the same MIDI; needs no audio download |

Every piece is encoded once and cached as float16 latents in `data/latents/<codec>/`.

### Listen to tokens without any model

```bash
uv run symphony render --midi samples/sample_0.mid --out outputs/audio
uv run symphony render --token-checkpoint runs/transformer/last.pt --n 2 --length 1024 --out outputs/audio
```

`render` plays MIDI, or tokens sampled from a token checkpoint, through a numpy additive synth (eight decaying
harmonics per note). It is a quick way to hear the token model; it is not a piano.

### Train on real recordings (GPU)

MAESTRO with audio is a 101 GB zip (about 120 GB unpacked, 200 hours); `symphony download` only fetches the
57 MB MIDI-only zip. The full archive unpacks into the same `data/maestro-v3.0.0/` directory and adds the `.wav`
files next to the `.midi` files:

```bash
curl -L -C - -o data/maestro-v3.0.0.zip https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip
unzip -n data/maestro-v3.0.0.zip -d data
uv sync --extra audio-pretrained          # adds transformers, for the pretrained codec

uv run --extra audio-pretrained symphony train-audio --source maestro --codec facebook/encodec_24khz --out runs/audio
```

The first run downloads the EnCodec weights (89 MB) from Hugging Face and encodes all 1276 recordings, which
takes a while and writes about 7 GB of latents; later runs start from the cache. Defaults (`AudioConfig` in
`src/symphony/audio/train.py`): 8 layers, d_model 512, 8 heads, 10 s windows (750 frames), batch 16, 200k steps
of AdamW at 1e-4, EMA 0.999, validation loss and a checkpoint every 1000 steps, `--resume` to continue.
**This run has not been done**: there is no GPU and no MAESTRO audio on the machine this was written on.

Any other collection of recordings trains an unconditional model:

```bash
uv run --extra audio-pretrained symphony train-audio --source folder --audio-dir path/to/recordings \
    --codec facebook/encodec_24khz --out runs/audio-folder
```

`--codec` also accepts another mono Hugging Face codec with the same layout (`descript/dac_44khz` loads through
the same wrapper, with 1024-dimensional latents), or the path of a `TinyCodec` checkpoint.

### Sample

```bash
# the audio model performs a MIDI file
uv run symphony sample-audio --checkpoint runs/audio/last.pt --midi some.mid --cfg-scale 2 --out outputs/audio
# the token model composes, the audio model performs (also writes the composed sample_<i>.mid)
uv run symphony sample-audio --checkpoint runs/audio/last.pt --token-checkpoint runs/transformer/last.pt --n 2 --length 1024
# no conditioning: free-running clips of the training window, or of --seconds
uv run symphony sample-audio --checkpoint runs/audio/last.pt --n 4
```

Add `--extra audio-pretrained` after `uv run` when the checkpoint uses a pretrained codec. A piece longer than
the training window is sampled as windows that overlap by an eighth and are cross-faded. `--steps` sets the
number of Euler steps (default 32).

### Evaluate

```bash
uv run symphony evaluate-audio --checkpoint runs/audio/last.pt --split validation --clips 16
```

`spectral_distance` compares the log-mel statistics (mean and spread of each of 64 bands) of generated clips with
held-out real clips, and prints the same number for white noise at matched loudness (the baseline to beat) and for
training clips (the floor). With MIDI it also prints `paired_distance`, the mean log-mel difference between each
generated clip and the real clip of the same piano-roll, and of a different piano-roll: the model follows its
conditioning only if the first is the lower one. Both are crude: they see timbre, loudness and note placement,
not whether the result sounds good. "Real" means the codec's reconstruction of the real clip, so these numbers
score the flow model, not the codec.

### CPU smoke run

Everything below is synth-rendered MAESTRO MIDI (first 45 s of the first 12 pieces of each split, 9 minutes of
training audio), on 2 CPU threads. It checks that the pipeline learns; it is not a trained model.

```bash
# A: tiny codec (1.05M parameters, 16 kHz, 50 frames/s x 32), then a flow model on its latents
uv run symphony train-codec --source rendered --max-files 12 --max-seconds 45 --width 16 --latent-dim 32 \
    --batch-size 8 --clip-seconds 0.5 --steps 700 --lr 1e-3 --warmup 50 --eval-every 100 \
    --device cpu --threads 2 --out runs/audio-smoke/codec
uv run symphony train-audio --source rendered --codec runs/audio-smoke/codec/last.pt --max-files 12 --max-seconds 45 \
    --seconds 4 --d-model 192 --n-layers 4 --n-heads 4 --batch-size 16 --steps 1500 --lr 1e-3 --warmup 50 \
    --ema 0.99 --eval-every 250 --eval-batches 4 --device cpu --threads 2 --out runs/audio-smoke/flow-tiny

# B: the same flow model on pretrained EnCodec latents (24 kHz, 75 frames/s x 128), batch 8, 1200 steps
uv run --extra audio-pretrained symphony train-audio --source rendered --codec facebook/encodec_24khz --max-files 12 \
    --max-seconds 45 --seconds 4 --d-model 192 --n-layers 4 --n-heads 4 --batch-size 8 --steps 1200 --lr 1e-3 \
    --warmup 50 --ema 0.99 --eval-every 200 --eval-batches 4 --device cpu --threads 2 --out runs/audio-smoke/flow-encodec
```

| | A: tiny codec | B: EnCodec |
| --- | --- | --- |
| flow model parameters | 2.49M | 2.53M |
| codec reconstruction loss, validation, first -> last eval | 4.06 -> 3.08 | pretrained |
| flow validation loss, first -> last eval | 0.317 -> 0.226 | 1.101 -> 0.620 |
| `spectral_distance`: generated / white noise / training clips | 0.56 / 5.43 / 0.43 | 1.58 / 5.12 / 0.50 |
| `paired_distance`: same piano-roll / other piano-roll / white noise | 0.58 / 1.47 / 4.28 | 1.54 / 2.00 / 4.34 |

`evaluate-audio`, 12 held-out 4 s clips, 32 Euler steps, guidance 2. Each run took 15 to 35 minutes, on a machine
that was heavily loaded by other jobs, so the times say little.

How to read this:

- Both flow models learn, beat the noise baseline by a wide margin and follow their conditioning (the clip
  generated from a piano-roll is closer to the real clip of that piano-roll than to another one).
- Run A's distances look good because they are measured against the tiny codec's own reconstructions, and that
  codec is poor: on held-out audio its reconstruction is 2.06 from the original in `paired_distance` (white noise:
  3.54). The samples have the right notes at the right times and a muffled, buzzy tone.
- Run B decodes through a good codec but the flow model is far from converged (1200 steps, 9 minutes of audio,
  128-dimensional latents): the samples are noisy and rough, with the notes recognisable underneath.
- The target is a synth, the validation loss was still falling when both runs stopped, and nobody has listened
  to these beyond checking that they are finite, the right length and not silent. Nothing here says how the
  design does on real recordings.

Sample WAVs are in `outputs/audio/` (gitignored): `*_performs_midi/` (12 s of a validation piece),
`*_performs_tokens/` (tokens composed by `runs/small`, then performed), `*_unconditional/`, and
`synth_reference/` (the same validation piece through the plain synth, for comparison).

### What is and is not validated

- Validated by tests (offline, CPU): the synth, the resampler and folder loader, codec shapes, MAESTRO
  audio/MIDI pairing on a miniature dataset in MAESTRO's layout, piano-roll alignment, flow training, sampling,
  checkpoints and the CLI.
- Validated by hand: `PretrainedCodec` with the real `facebook/encodec_24khz` weights. On 10 s of rendered piano,
  decoding the unquantised encoder output reconstructs the input as well as the codec's own 24 kbps quantised
  path (log-mel difference 1.21 vs 1.22; white noise 3.92). The folder loader read four public-domain piano
  files from Wikimedia Commons (three mp3, one Ogg Opus; 44.1 and 48 kHz stereo).
  A 400-step unconditional run on the first minute of those four files (EnCodec latents, one file held out)
  trained without error: validation loss 1.36 -> 1.12, `spectral_distance` 2.01 against 3.42 for noise and 1.25
  for training clips. Three minutes of audio prove the code path, nothing more.
- Not validated: training on MAESTRO audio or on any GPU; whether the default model size and schedule are good
  for it; DAC with real weights (only its interface was checked, with random weights); `mps` and `cuda` for the
  audio code.
- Known limits: mono only; windows of a long performance are sampled independently, so the noise floor can
  change at a seam; the metrics are spectral statistics, not a listening test and not FAD.

## Tests

```bash
uv run pytest -q
OMP_NUM_THREADS=1 uv run pytest -q     # on a busy machine
```

Every learning component has a mini training test that runs on CPU in seconds:

- `tests/test_training.py`: the LSTM and the Transformer each train for 40 steps and the loss must fall;
  checkpoint reload and resume are checked too.
- `tests/test_rl.py`: a tiny pretrained Transformer is fine-tuned for a few dozen updates; mean reward must
  rise while KL to the prior stays bounded.

- `tests/test_audio.py`: a tiny codec is trained on synth-rendered pieces, then a tiny flow model on its latents;
  both losses must fall, the checkpoint must reload and resume, and sampled WAVs (unconditional, piano-roll
  conditioned, through the CLI) must be finite and exactly the right length.

The rest are unit tests for the tokenizer round trip, the Transformer (causality, RoPE relative-position
property, cache equals full forward), sampling, metrics and every reward rule, and for the audio side: the synth, the resampler and folder loader, codec
shapes, the MAESTRO audio/MIDI pairing and latent cache, and the alignment of piano-roll frames with samples and
latents. The `PretrainedCodec` wrapper is tested against randomly initialised `transformers` models, so no test
downloads anything; that one test is skipped if the `audio-pretrained` extra is not installed. The training tests use the
first three MAESTRO training pieces when `data/` exists and synthetic pieces otherwise, so the suite passes
offline.
