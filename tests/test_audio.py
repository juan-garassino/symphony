"""Audio mode: unit tests for the synth, loader, codec and conditioning, and a mini training run
(tiny codec, then tiny flow model, on synth-rendered pieces) that must reduce both losses on CPU."""
import csv

import numpy as np
import pytest
import soundfile as sf
import torch

from conftest import synthetic_piece
from symphony.audio.codec import CodecConfig, PretrainedCodec, TinyCodec, load_codec, stft_loss, train_codec
from symphony.audio.data import (COND_DIM, LOW_PITCH, N_KEYS, AudioPiece, audio_files, encode_wave, eval_batches,
                                 list_sources, load_audio, load_pieces, piano_roll, random_batch, resample)
from symphony.audio.metrics import noise_like, paired_distance, spectral_distance
from symphony.audio.model import FlowTransformer, flow_loss, sample_latents
from symphony.audio.render import render_notes, render_tokens, write_wav
from symphony.audio.sample import evaluate_audio, generate, perform
from symphony.audio.train import AudioConfig, load_checkpoint, train_audio
from symphony.cli import main
from symphony.data import MAESTRO_DIR
from symphony.tokenizer import decode_tokens, encode_notes, notes_to_midi

SR = 8000


def sine(freq, seconds, sr):
    return np.sin(2 * np.pi * freq * np.arange(round(seconds * sr)) / sr).astype(np.float32)


def peak_hz(wav, sr):
    return np.abs(np.fft.rfft(wav)).argmax() * sr / len(wav)


# ----------------------------------------------------------------------------- synth


def test_synth_plays_the_right_pitch_at_the_right_time():
    wav = render_notes([(69, 100, 0.5, 1.0)], SR, duration=2.0)
    assert wav.dtype == np.float32 and len(wav) == 2 * SR and np.abs(wav).max() <= 1.0
    assert np.all(wav[: SR // 2] == 0)  # silent before the note starts
    assert peak_hz(wav[SR // 2 : SR], SR) == pytest.approx(440, abs=2)
    held, released = np.abs(wav[SR // 2 : SR]).max(), np.abs(wav[int(1.4 * SR) :]).max()
    assert held > 0.05 and released < 0.01 * held  # the release dies away
    octave = render_notes([(81, 100, 0.0, 0.5)], SR, duration=0.5)
    assert peak_hz(octave, SR) == pytest.approx(880, abs=4)


def test_synth_velocity_and_default_length():
    soft, loud = (np.abs(render_notes([(60, v, 0.0, 0.5)], SR)).max() for v in (30, 110))
    assert loud > 2 * soft
    assert len(render_notes([(60, 80, 0.0, 1.0)], SR)) == pytest.approx(1.3 * SR, abs=2)  # note + release tail
    assert len(render_notes([], SR, duration=0.25)) == SR // 4


def test_render_tokens_and_wav_round_trip(tmp_path):
    notes = [(60, 80, 0.0, 0.5), (64, 80, 0.5, 1.0)]
    wav = render_tokens(encode_notes(notes), SR)
    np.testing.assert_array_equal(wav, render_notes(decode_tokens(encode_notes(notes)), SR))
    path = write_wav(tmp_path / "a" / "x.wav", torch.from_numpy(wav)[None], SR)
    back, sr = sf.read(path, dtype="float32")
    assert sr == SR and back.shape == wav.shape and np.abs(back - wav).max() < 1e-3


# ----------------------------------------------------------------------------- loader


def test_resample_keeps_pitch_and_removes_what_cannot_be_represented():
    down = resample(sine(440, 1.0, 44100), 44100, 16000)
    assert len(down) == 16000
    assert np.abs(down[200:-200] - sine(440, 1.0, 16000)[200:-200]).max() < 0.01
    assert np.abs(resample(sine(10000, 1.0, 44100), 44100, 16000)[200:-200]).max() < 0.01  # above the new Nyquist
    up = resample(sine(440, 0.5, 8000), 8000, 16000)
    assert len(up) == 8000 and np.abs(up[200:-200] - sine(440, 0.5, 16000)[200:-200]).max() < 0.01


def test_folder_loader_reads_mono_resampled_audio(tmp_path):
    stereo = np.stack([sine(440, 1.0, 44100), sine(440, 1.0, 44100)], axis=1) * 0.5
    sf.write(tmp_path / "b.wav", stereo, 44100)
    (tmp_path / "sub").mkdir()
    sf.write(tmp_path / "sub" / "a.flac", sine(220, 2.0, 22050) * 0.5, 22050)
    (tmp_path / "notes.txt").write_text("not audio")

    files = audio_files(tmp_path)
    assert [f.name for f in files] == ["b.wav", "a.flac"]
    wav = load_audio(files[0], 16000)
    assert wav.dtype == np.float32 and wav.ndim == 1 and len(wav) == 16000
    assert peak_hz(wav, 16000) == pytest.approx(440, abs=2) and np.abs(wav).max() == pytest.approx(0.5, abs=0.02)
    assert len(load_audio(files[1], 16000, max_seconds=0.5)) == 8000

    # no official split for a folder: the last file is held out
    assert [s.audio.name for s in list_sources("folder", "train", audio_dir=tmp_path)] == ["b.wav"]
    (held,) = list_sources("folder", "validation", audio_dir=tmp_path)
    assert held.audio.name == "a.flac" and held.midi is None
    with pytest.raises(FileNotFoundError):
        list_sources("folder", "train", audio_dir=tmp_path / "sub" / "nothing")


# ----------------------------------------------------------------------------- codec


def test_tiny_codec_shapes_round_trip():
    codec = TinyCodec(SR, latent_dim=8, width=8, strides="4,5,4").eval()
    assert codec.hop == 80 and codec.frame_rate == 100
    wav = torch.randn(2, 1, 80 * 25)
    latents = codec.encode(wav)
    assert latents.shape == (2, 8, 25) and latents.abs().max() <= 1
    assert codec.decode(latents).shape == wav.shape
    assert codec.decode(torch.randn(1, 8, 7)).shape == (1, 1, 560)  # any number of frames


def test_encode_wave_covers_the_whole_waveform():
    codec = TinyCodec(SR, latent_dim=8, width=8, strides="4,5,4").eval()
    wav = np.random.default_rng(0).standard_normal(80 * 130 + 17).astype(np.float32)
    latents = encode_wave(codec, wav, chunk_seconds=0.5)  # 50-frame chunks, so three of them
    assert latents.shape == (131, 8) and latents.dtype == np.float16
    direct = codec.encode(torch.from_numpy(wav[: 80 * 50])[None, None])[0].T
    np.testing.assert_allclose(latents[:50], direct.detach().numpy(), atol=2e-3)


def test_pretrained_codec_wrapper_without_network():
    """The wrapper against the real transformers classes with random weights: no download."""
    transformers = pytest.importorskip("transformers")
    encodec = transformers.EncodecModel(transformers.EncodecConfig(num_filters=4, hidden_size=24))
    dac = transformers.DacModel(transformers.DacConfig(encoder_hidden_size=4, decoder_hidden_size=64))
    for model, hop, dim in ((encodec, 320, 24), (dac, 512, 64)):
        codec = PretrainedCodec("random-init", model=model)
        assert (codec.hop, codec.latent_dim) == (hop, dim) and codec.sample_rate in (16000, 24000)
        wav = torch.randn(1, 1, hop * 10)
        latents = codec.encode(wav)
        assert latents.shape == (1, dim, 10) and codec.decode(latents).shape == wav.shape
        assert not any(p.requires_grad for p in codec.parameters()) and not codec.train().training
    stereo = transformers.EncodecConfig(audio_channels=2, normalize=True, chunk_length_s=1.0, overlap=0.01)
    with pytest.raises(ValueError):
        PretrainedCodec("stereo", model=transformers.EncodecModel(stereo))


# ----------------------------------------------------------------------------- conditioning


def test_piano_roll_columns_and_frames():
    notes = np.array([(60, 127, 1.0, 1.5), (72, 64, 0.2, 0.3), (10, 90, 0.0, 9.0)], dtype=np.float32)  # pitch 10 is off the piano
    roll = piano_roll(notes, 0.0, 100, 0.02)
    assert roll.shape == (100, COND_DIM) and COND_DIM == 2 * N_KEYS
    key = 60 - LOW_PITCH
    assert np.flatnonzero(roll[:, key]).tolist() == list(range(50, 75)) and roll[50, key] == 1.0
    assert np.flatnonzero(roll[:, N_KEYS + key]).tolist() == [50]  # onset only in the first frame
    assert roll[10:15, 72 - LOW_PITCH] == pytest.approx(64 / 127)
    assert roll.sum() == pytest.approx(25 + 1 + (5 + 1) * 64 / 127)

    # a window that starts mid-note: the note is held from frame 0 but has no onset
    late = piano_roll(notes, 1.2, 50, 0.02)
    assert np.flatnonzero(late[:, key]).tolist() == list(range(0, 15)) and late[:, N_KEYS + key].sum() == 0


def test_piano_roll_is_aligned_with_the_audio_and_the_latents():
    """Frame i of the roll, frame i of the latents and samples [i * hop, (i + 1) * hop) are the same time span."""
    codec = TinyCodec(SR, latent_dim=8, width=8, strides="4,5,4").eval()
    notes = np.array([(57, 100, 0.6, 0.9), (64, 100, 1.7, 2.1), (69, 100, 2.9, 3.2)], dtype=np.float32)
    wav = render_notes(notes.tolist(), SR, duration=4.0)
    frame_seconds = codec.hop / SR
    piece = AudioPiece(encode_wave(codec, wav), notes)
    assert len(piece.latents) == round(4.0 / frame_seconds)

    roll = piano_roll(notes, 0.0, len(piece.latents), frame_seconds)
    energy = (wav.reshape(-1, codec.hop) ** 2).mean(1)  # per latent frame
    onsets = np.flatnonzero(roll[:, N_KEYS:].any(1))
    assert onsets.tolist() == [60, 170, 290]
    for f in onsets:
        assert energy[f - 1] < 0.02 * energy[f : f + 3].max()  # sound starts in the onset frame, not before
    sounding = roll[:, :N_KEYS].any(1)
    assert energy[sounding].min() > 100 * energy[:60].max()

    # windows cut by the batcher carry the roll of their own time span
    batches = list(eval_batches([piece], batch_size=2, frames=100, frame_seconds=frame_seconds))
    latents, cond = batches[1]
    assert latents.shape == (2, 100, 8) and cond.shape == (2, 100, COND_DIM)
    np.testing.assert_array_equal(cond[0].numpy(), roll[200:300])
    np.testing.assert_array_equal(latents[1].numpy(), piece.latents[300:400].astype(np.float32))
    latents, cond = random_batch([piece], 4, 100, frame_seconds, np.random.default_rng(0))
    for row_latents, row_cond in zip(latents.numpy(), cond.numpy()):
        first = next(f for f in range(301) if np.array_equal(piece.latents[f : f + 100].astype(np.float32), row_latents))
        np.testing.assert_array_equal(row_cond, roll[first : first + 100])


def test_maestro_pairs_audio_with_its_midi_and_caches_latents(tmp_path, monkeypatch):
    """A two-piece dataset in MAESTRO's layout: CSV + recordings + MIDI."""
    root = tmp_path / MAESTRO_DIR
    (root / "2004").mkdir(parents=True)
    rows = []
    for i, split in enumerate(["train", "validation"]):
        notes = [(60 + 4 * i, 90, 0.5, 1.0), (67, 90, 1.5, 2.5)]
        notes_to_midi(notes, root / "2004" / f"p{i}.midi")
        sf.write(root / "2004" / f"p{i}.wav", render_notes(notes, 44100, duration=3.0), 44100)
        rows.append({"split": split, "midi_filename": f"2004/p{i}.midi", "audio_filename": f"2004/p{i}.wav"})
    with open(root / f"{MAESTRO_DIR}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    codec = TinyCodec(SR, latent_dim=8, width=8, strides="4,5,4").eval()
    (src,) = list_sources("maestro", "validation", tmp_path)
    assert src.audio.name == "p1.wav" and src.midi.name == "p1.midi"
    (piece,) = load_pieces(codec, [src], tmp_path / "latents", verbose=False)
    assert piece.latents.shape == (300, 8)  # 3 s at 100 frames/s, resampled from 44.1 kHz
    assert piece.notes[:, 0].tolist() == [64, 67] and piece.notes[:, 2].tolist() == pytest.approx([0.5, 1.5], abs=0.01)

    # the rendered source needs no audio files and yields the same notes
    (rendered,) = load_pieces(codec, list_sources("rendered", "validation", tmp_path), tmp_path / "latents", verbose=False)
    assert rendered.notes.tolist() == piece.notes.tolist() and abs(len(rendered.latents) - 300) <= 60

    monkeypatch.setattr(codec, "encode", lambda wav: pytest.fail("the cache should have been used"))
    (again,) = load_pieces(codec, [src], tmp_path / "latents", verbose=False)
    np.testing.assert_array_equal(again.latents, piece.latents)

    (root / "2004" / "p0.wav").unlink()
    with pytest.raises(FileNotFoundError, match="MIDI-only"):
        list_sources("maestro", "train", tmp_path)


# ----------------------------------------------------------------------------- model and metrics


def test_flow_model_shapes_and_guidance():
    torch.manual_seed(0)
    model = FlowTransformer(latent_dim=8, d_model=32, n_layers=2, n_heads=2)
    with torch.no_grad():
        # the output layer, the time modulation and the null embedding start at zero: give them something to say
        for p in (model.out.weight, model.null, *(b.modulation.weight for b in model.blocks)):
            p.normal_(std=0.5)
    x, t, cond = torch.randn(3, 20, 8), torch.rand(3), torch.rand(3, 20, COND_DIM)
    v = model(x, t, cond)
    assert v.shape == x.shape and model(x[:, :11], t, cond[:, :11]).shape == (3, 11, 8)
    assert not torch.allclose(v, model(x, t))  # the piano-roll matters
    dropped = model(x, t, cond, drop=torch.tensor([True, False, False]))
    torch.testing.assert_close(dropped[0], model(x, t)[0], atol=1e-5, rtol=1e-5)  # a dropped row is unconditional
    torch.testing.assert_close(dropped[1:], v[1:], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(v, model(x, 1 - t, cond))  # so does the time

    noise = torch.randn(2, 20, 8)
    plain = sample_latents(model, noise, cond[:2], steps=4, cfg_scale=1.0)
    assert plain.shape == noise.shape and torch.isfinite(plain).all()
    assert not torch.allclose(plain, sample_latents(model, noise, cond[:2], steps=4, cfg_scale=3.0))
    torch.testing.assert_close(sample_latents(model, noise, None, steps=4, cfg_scale=3.0), sample_latents(model, noise, None, steps=4))

    model.latent_mean, model.latent_std = torch.full((8,), 2.0), torch.full((8,), 4.0)
    torch.testing.assert_close(model.denormalize(model.normalize(x)), x, atol=1e-5, rtol=1e-5)


def test_spectral_distance_ranks_noise_last():
    def clips(seed):
        rng = np.random.default_rng(seed)
        return torch.from_numpy(np.stack([render_notes([(int(p), 90, 0.0, 0.9)], SR, duration=1.0) for p in rng.integers(55, 80, 6)]))

    a, b = clips(0), clips(1)
    assert spectral_distance(a, a, SR) == 0 and paired_distance(a, a, SR) == 0
    noise = noise_like(a)
    assert noise.pow(2).mean(-1).sqrt() == pytest.approx(a.pow(2).mean(-1).sqrt().numpy(), rel=1e-4)
    assert spectral_distance(a, b, SR) < 0.3 * spectral_distance(noise, b, SR)
    assert stft_loss(a, a) == 0 and stft_loss(noise, a) > stft_loss(0.9 * a, a) > 0


# ----------------------------------------------------------------------------- mini training


@pytest.fixture(scope="module")
def note_sets():
    """Three synthetic pieces (about 20 s each) as note arrays."""
    return [np.array(decode_tokens(synthetic_piece(seed, n_notes=60)), dtype=np.float32) for seed in range(3)]


@pytest.fixture(scope="module")
def trained(note_sets, tmp_path_factory):
    """Tiny codec, then tiny flow model on its latents: the whole audio pipeline, on CPU, offline."""
    tmp = tmp_path_factory.mktemp("audio")
    waves = [render_notes(n.tolist(), SR) for n in note_sets]
    codec_run = train_codec(CodecConfig(sample_rate=SR, latent_dim=8, width=8, strides="4,5,4", clip_seconds=0.5, batch_size=8,
                                        steps=40, lr=2e-3, warmup=5, eval_every=20, out=str(tmp / "codec"), device="cpu", threads=1),
                            waves, waves)
    codec = load_codec(tmp / "codec" / "last.pt")
    pieces = [AudioPiece(encode_wave(codec, w), n) for w, n in zip(waves, note_sets)]
    cfg = AudioConfig(codec=str(tmp / "codec" / "last.pt"), seconds=1.0, d_model=64, n_layers=2, n_heads=4, batch_size=16, steps=150,
                      lr=3e-3, warmup=5, ema=0.9, eval_every=75, eval_batches=2, out=str(tmp / "audio"), device="cpu", threads=1)
    return {"codec_run": codec_run, "codec": codec, "pieces": pieces, "cfg": cfg, "run": train_audio(cfg, pieces, pieces, codec), "tmp": tmp}


def test_mini_codec_training_loss_falls(trained):
    run = trained["codec_run"]
    first, last = np.mean(run["losses"][:3]), np.mean(run["losses"][-5:])
    assert last < 0.75 * first, (first, last)
    assert run["history"][-1]["val_loss"] < run["history"][0]["val_loss"]
    codec = trained["codec"]
    assert codec.name.startswith("tiny-") and not codec.training and (codec.hop, codec.latent_dim, codec.sample_rate) == (80, 8, SR)


def test_mini_flow_training_loss_falls(trained):
    losses, history = trained["run"]["losses"], trained["run"]["history"]
    first, last = np.mean(losses[:5]), np.mean(losses[-10:])
    assert last < first - 0.3, (first, last)
    assert history[-1]["val_loss"] < history[0]["val_loss"]

    model, codec, cfg, ckpt = load_checkpoint(trained["tmp"] / "audio" / "last.pt")
    assert ckpt["step"] == 150 and ckpt["conditional"] and cfg.seconds == 1.0
    assert codec.name == trained["codec"].name  # reloaded from the path stored in the config
    assert model.latent_std.min() > 0 and not torch.allclose(model.latent_std, torch.ones(8))  # statistics travel with the weights
    # the saved weights are the averaged ones; the raw ones are kept for resuming
    assert not torch.equal(ckpt["model"]["out.weight"], ckpt["raw_model"]["out.weight"])


def test_resume_continues_from_checkpoint(trained):
    import dataclasses

    cfg = dataclasses.replace(trained["cfg"], steps=160, eval_every=10, resume=True)
    run = train_audio(cfg, trained["pieces"], trained["pieces"], trained["codec"])
    assert len(run["losses"]) == 10 and [h["step"] for h in run["history"]] == [75, 150, 160]


def test_sampled_wav_is_finite_and_the_right_length(trained, note_sets):
    model, codec = trained["run"]["model"], trained["codec"]
    wav = generate(model, codec, n_frames=100, n=2, steps=4)
    assert wav.shape == (2, 100 * codec.hop) and torch.isfinite(wav).all() and wav.abs().max() > 0

    cond = torch.from_numpy(np.stack([piano_roll(note_sets[0], 0.0, 100, 0.01)]))
    guided = generate(model, codec, 100, cond, steps=4, cfg_scale=2.0)
    assert guided.shape == (1, 8000) and torch.isfinite(guided).all()
    assert not torch.allclose(guided, generate(model, codec, 100, cond, steps=4, cfg_scale=1.0))

    # a 3.3 s performance from 1 s windows: overlapping windows, cross-faded
    notes = note_sets[0][note_sets[0][:, 3] <= 3.3]
    played = perform(model, codec, notes, window=100, steps=4)
    assert played.ndim == 1 and torch.isfinite(played).all()
    assert len(played) == int(np.ceil(notes[:, 3].max() * 100)) * codec.hop
    assert len(perform(model, codec, notes[:2], window=100, steps=2)) < 100 * codec.hop  # shorter than one window

    result = evaluate_audio(model, codec, trained["pieces"], trained["pieces"], frames=100, clips=4, steps=4)
    assert result["clips"] == 4 and set(result["paired_distance"]) == {"same_piano_roll", "other_piano_roll", "noise"}
    assert all(np.isfinite(v) for v in result["spectral_distance"].values()) and result["spectral_distance"]["train_clips"] == 0


def test_cli_render_and_sample_audio(trained, note_sets, tmp_path):
    midi = tmp_path / "tune.mid"
    notes_to_midi([(int(p), int(v), s, e) for p, v, s, e in note_sets[1][:12].tolist()], midi)
    seconds = float(note_sets[1][:12, 3].max())

    main(["render", "--midi", str(midi), "--out", str(tmp_path / "synth"), "--sample-rate", str(SR)])
    wav, sr = sf.read(tmp_path / "synth" / "tune.wav")
    assert sr == SR and len(wav) == pytest.approx((seconds + 0.3) * SR, abs=SR * 0.02) and np.abs(wav).max() > 0.01

    ckpt = str(trained["tmp"] / "audio" / "last.pt")
    main(["sample-audio", "--checkpoint", ckpt, "--midi", str(midi), "--out", str(tmp_path / "performed"), "--steps", "2", "--device", "cpu"])
    wav, sr = sf.read(tmp_path / "performed" / "tune.wav")
    assert sr == SR and np.isfinite(wav).all() and len(wav) == pytest.approx(seconds * SR, abs=SR * 0.02)

    main(["sample-audio", "--checkpoint", ckpt, "--n", "2", "--seconds", "0.5", "--out", str(tmp_path / "free"), "--steps", "2", "--device", "cpu"])
    for i in range(2):
        wav, sr = sf.read(tmp_path / "free" / f"sample_{i}.wav")
        assert sr == SR and len(wav) == SR // 2 and np.isfinite(wav).all()
