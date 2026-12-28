"""Command line: symphony {download,train,evaluate,generate,rl} for tokens,
{render,train-codec,train-audio,sample-audio,evaluate-audio} for audio."""
import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from .audio.codec import CodecConfig, train_codec
from .audio.train import AudioConfig, train_audio
from .data import download_maestro, load_split, random_batch
from .metrics import music_metrics
from .rl import RLConfig, run as run_rl
from .sample import sample
from .tokenizer import END, PAD, VELOCITY, decode_midi, decode_tokens, encode_midi, midi_to_notes, notes_to_midi
from .train import TrainConfig, evaluate, load_checkpoint, pick_device, train


def add_config_args(parser: argparse.ArgumentParser, config_cls) -> None:
    """One --flag per dataclass field, typed from its default."""
    for f in dataclasses.fields(config_cls):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            kind = int if f.default is None else type(f.default)
            parser.add_argument(flag, type=kind, default=f.default)


def config_from_args(args: argparse.Namespace, config_cls):
    return config_cls(**{f.name: getattr(args, f.name) for f in dataclasses.fields(config_cls)})


def cmd_evaluate(args) -> None:
    device = pick_device(args.device)
    model, cfg, _ = load_checkpoint(args.checkpoint, device)
    pieces = load_split(args.data_dir, args.split, args.max_files)
    result = evaluate(model, pieces, cfg.batch_size, cfg.seq_len, args.max_batches)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    real = random_batch(pieces, args.samples, args.primer_len + args.sample_len - 1, rng)
    generated = sample(model, real[:, : args.primer_len].to(device), args.sample_len, args.temperature, args.top_p, forbid=(END, PAD))
    result["real"] = music_metrics(real[:, args.primer_len :].tolist())
    result["generated"] = music_metrics(generated[:, args.primer_len :].tolist())
    print(json.dumps(result, indent=1))


def cmd_generate(args) -> None:
    device = pick_device(args.device)
    model, _, _ = load_checkpoint(args.checkpoint, device)
    torch.manual_seed(args.seed)
    if args.primer:
        primer = encode_midi(args.primer)[: args.primer_len]
    else:
        # training crops start anywhere, so a lone mezzo-forte velocity token is an in-distribution opening
        primer = [VELOCITY + 16]
    primer = torch.tensor([primer] * args.n, device=device)
    tokens = sample(model, primer, args.length, args.temperature, args.top_p)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(tokens.tolist()):
        path = out / f"sample_{i}.mid"
        decode_midi(row, path)
        print(path)


def compose(args, device) -> list[list[int]]:
    """Token sequences from a token-model checkpoint, as `generate` would write them."""
    if not args.token_checkpoint:
        raise SystemExit("give --midi, or --token-checkpoint to compose the notes")
    model, _, _ = load_checkpoint(args.token_checkpoint, device)
    primer = torch.tensor([[VELOCITY + 16]] * args.n, device=device)
    return sample(model, primer, args.length, args.temperature, args.top_p).tolist()


def cmd_render(args) -> None:
    """Tokens or MIDI -> WAV through the additive synth. No model involved."""
    from .audio.render import render_notes, write_wav

    out = Path(args.out)
    if args.midi:
        named = [(Path(m).stem, midi_to_notes(m)) for m in args.midi]
    else:
        torch.manual_seed(args.seed)
        rows = compose(args, pick_device(args.device))
        named = [(f"sample_{i}", decode_tokens(row)) for i, row in enumerate(rows)]
    out.mkdir(parents=True, exist_ok=True)
    for name, notes in named:
        if not args.midi:
            notes_to_midi(notes, out / f"{name}.mid")
        print(write_wav(out / f"{name}.wav", render_notes(notes, args.sample_rate), args.sample_rate))


def cmd_sample_audio(args) -> None:
    """Unconditional clips, or a performance of a MIDI file or of tokens composed by a token model."""
    from .audio.render import write_wav
    from .audio.sample import generate, perform
    from .audio.train import load_checkpoint as load_audio_checkpoint, window_frames

    device = pick_device(args.device)
    model, codec, cfg, ckpt = load_audio_checkpoint(args.checkpoint, device)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    window = window_frames(cfg, codec)
    if args.midi or args.token_checkpoint:
        if not ckpt["conditional"]:
            raise SystemExit(f"{args.checkpoint} was trained without MIDI, so it can only sample unconditionally")
        if args.midi:
            named = [(Path(m).stem, midi_to_notes(m)) for m in args.midi]
        else:
            named = [(f"sample_{i}", decode_tokens(row)) for i, row in enumerate(compose(args, device))]
            for name, notes in named:
                notes_to_midi(notes, out / f"{name}.mid")
        for i, (name, notes) in enumerate(named):
            if args.seconds:
                notes = [(p, v, s, min(e, args.seconds)) for p, v, s, e in notes if s < args.seconds]
            wav = perform(model, codec, notes, window, args.steps, args.cfg_scale, args.seed + 1000 * i)
            print(write_wav(out / f"{name}.wav", wav, codec.sample_rate))
    else:
        frames = round(args.seconds * codec.frame_rate) if args.seconds else window
        for i, wav in enumerate(generate(model, codec, frames, None, args.n, args.steps, seed=args.seed)):
            print(write_wav(out / f"sample_{i}.wav", wav, codec.sample_rate))


def cmd_evaluate_audio(args) -> None:
    from .audio.data import list_sources, load_pieces
    from .audio.sample import evaluate_audio
    from .audio.train import load_checkpoint as load_audio_checkpoint, window_frames

    device = pick_device(args.device)
    model, codec, cfg, _ = load_audio_checkpoint(args.checkpoint, device)
    cache = Path(cfg.data_dir) / "latents"
    pieces = {split: load_pieces(codec, list_sources(cfg.source, split, cfg.data_dir, cfg.audio_dir, cfg.max_files), cache, cfg.max_seconds)
              for split in ("train", args.split)}
    result = evaluate_audio(model, codec, pieces[args.split], pieces["train"], window_frames(cfg, codec),
                            args.clips, args.steps, args.cfg_scale, args.seed)
    print(json.dumps(result, indent=1))


def add_compose_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--token-checkpoint", help="token-model checkpoint that composes the notes")
    p.add_argument("--n", type=int, default=1, help="pieces to compose, or unconditional clips to sample")
    p.add_argument("--length", type=int, default=1024, help="tokens to compose")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="symphony", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download MAESTRO v3 MIDI")
    p.add_argument("--data-dir", default="data")

    p = sub.add_parser("train", help="train an LSTM or Transformer")
    add_config_args(p, TrainConfig)

    p = sub.add_parser("evaluate", help="held-out perplexity and music metrics, generated vs real")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--split", default="test", choices=["validation", "test"])
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--primer-len", type=int, default=128)
    p.add_argument("--sample-len", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)

    p = sub.add_parser("generate", help="sample .mid files")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="samples")
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--length", type=int, default=2048, help="tokens to generate")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--primer", help="MIDI file to continue")
    p.add_argument("--primer-len", type=int, default=256, help="tokens of the primer to keep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)

    p = sub.add_parser("rl", help="RL fine-tune a pretrained checkpoint")
    add_config_args(p, RLConfig)

    p = sub.add_parser("render", help="tokens or MIDI -> WAV with the built-in additive synth")
    p.add_argument("--midi", nargs="+", help="MIDI files to render; without it --token-checkpoint composes")
    p.add_argument("--out", default="outputs/audio")
    p.add_argument("--sample-rate", type=int, default=16000)
    add_compose_args(p)

    p = sub.add_parser("train-codec", help="audio: train the tiny conv autoencoder")
    add_config_args(p, CodecConfig)

    p = sub.add_parser("train-audio", help="audio: train the flow-matching Transformer on codec latents")
    add_config_args(p, AudioConfig)

    p = sub.add_parser("sample-audio", help="audio: sample WAVs, unconditional or performing MIDI / composed tokens")
    p.add_argument("--checkpoint", required=True, help="audio-model checkpoint")
    p.add_argument("--midi", nargs="+", help="MIDI files to perform")
    p.add_argument("--out", default="outputs/audio")
    p.add_argument("--seconds", type=float, default=0.0, help="clip length; 0 = the training window, or the whole piece")
    p.add_argument("--steps", type=int, default=32, help="Euler steps")
    p.add_argument("--cfg-scale", type=float, default=2.0, help="classifier-free guidance; 1 = plain conditional")
    add_compose_args(p)

    p = sub.add_parser("evaluate-audio", help="audio: spectral distance of generated vs held-out clips, with a noise baseline")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--clips", type=int, default=16)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--cfg-scale", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)

    args = parser.parse_args(argv)
    if getattr(args, "threads", 0):
        torch.set_num_threads(args.threads)
    if args.command == "download":
        print(download_maestro(args.data_dir))
    elif args.command == "train":
        train(config_from_args(args, TrainConfig))
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "rl":
        run_rl(config_from_args(args, RLConfig))
    elif args.command == "render":
        cmd_render(args)
    elif args.command == "train-codec":
        train_codec(config_from_args(args, CodecConfig))
    elif args.command == "train-audio":
        train_audio(config_from_args(args, AudioConfig))
    elif args.command == "sample-audio":
        cmd_sample_audio(args)
    elif args.command == "evaluate-audio":
        cmd_evaluate_audio(args)


if __name__ == "__main__":
    main()
