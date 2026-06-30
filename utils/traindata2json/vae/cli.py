"""CLI for VAE latent encoding from align manifest + episode JPGs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from traindata2json.vae.encode import (
    DEFAULT_VAE_PATH,
    EncodeConfig,
    encode_jpg,
    latent_from_manifest,
    latent_pair_from_manifest,
    validate_latent_alignment,
    write_latent_pair,
    write_latent_pt,
)
from traindata2json.vae.preprocess import D405_RGB, D435_RGB


def cmd_from_manifest(args: argparse.Namespace) -> None:
    config = EncodeConfig(
        vae_path=str(args.vae_path),
        device=args.device,
        batch_size=args.batch_size,
        use_sample=not args.use_mode,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latents = latent_pair_from_manifest(
        args.manifest, args.episode_dir, config=config
    )
    written = write_latent_pair(latents, out_dir)

    report = validate_latent_alignment(
        args.manifest,
        {D435_RGB: written[D435_RGB], D405_RGB: written[D405_RGB]},
        proprio_path=args.proprio,
    )
    print(f"wrote {written[D435_RGB]} shape={tuple(latents[D435_RGB].shape)}")
    print(f"wrote {written[D405_RGB]} shape={tuple(latents[D405_RGB].shape)}")
    print(json.dumps(report, indent=2))


def cmd_single_camera(args: argparse.Namespace) -> None:
    config = EncodeConfig(
        vae_path=str(args.vae_path),
        device=args.device,
        use_sample=not args.use_mode,
    )
    z = encode_jpg(args.image, args.camera, config=config)
    write_latent_pt(z, args.output)
    print(f"wrote {args.output} shape={tuple(z.shape)}")


def cmd_single(args: argparse.Namespace) -> None:
    config = EncodeConfig(
        vae_path=str(args.vae_path),
        device=args.device,
        use_sample=not args.use_mode,
    )
    z = encode_jpg(args.image, args.camera, config=config)
    print(json.dumps({"shape": list(z.shape), "dtype": str(z.dtype)}))


def cmd_validate(args: argparse.Namespace) -> None:
    latent_paths = {
        D435_RGB: args.latent_d435,
        D405_RGB: args.latent_d405,
    }
    report = validate_latent_alignment(
        args.manifest, latent_paths, proprio_path=args.proprio
    )
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode episode JPGs to SVD VAE latents (T,4,32,32)."
    )
    parser.add_argument(
        "--vae-path",
        type=Path,
        default=Path(DEFAULT_VAE_PATH),
        help="HuggingFace-style model dir containing vae/",
    )
    parser.add_argument(
        "--device", default="cuda", help="cuda or cpu (falls back to cpu if no GPU)"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--use-mode",
        action="store_true",
        help="Use latent_dist.mode() instead of sample()",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser(
        "from-manifest", help="Encode d435+d405 from align manifest"
    )
    p_manifest.add_argument("--manifest", type=Path, required=True)
    p_manifest.add_argument("--episode-dir", type=Path, required=True)
    p_manifest.add_argument("--out-dir", type=Path, required=True)
    p_manifest.add_argument("--proprio", type=Path, default=None)
    p_manifest.set_defaults(func=cmd_from_manifest)

    p_cam = sub.add_parser("single-camera", help="Encode one camera stream to .pt")
    p_cam.add_argument("--image", type=Path, required=True, help="First JPG (unused if manifest-style batch not needed)")
    p_cam.add_argument(
        "--camera", required=True, choices=[D435_RGB, D405_RGB]
    )
    p_cam.add_argument("--output", type=Path, required=True)
    p_cam.set_defaults(func=cmd_single_camera)

    p_one = sub.add_parser("single", help="Encode one JPG, print shape JSON")
    p_one.add_argument("--image", type=Path, required=True)
    p_one.add_argument("--camera", required=True, choices=[D435_RGB, D405_RGB])
    p_one.set_defaults(func=cmd_single)

    p_val = sub.add_parser("validate", help="Check latent T vs manifest/proprio")
    p_val.add_argument("--manifest", type=Path, required=True)
    p_val.add_argument("--latent-d435", type=Path, required=True)
    p_val.add_argument("--latent-d405", type=Path, required=True)
    p_val.add_argument("--proprio", type=Path, default=None)
    p_val.set_defaults(func=cmd_validate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
