
import argparse

from chaos_image_encryption.image_cipher import (
    encrypt_image,
    decrypt_image,
)

p = argparse.ArgumentParser(
    description="Three-layer chaotic image encryption (research reproduction)"
)

sub = p.add_subparsers(dest="command", required=True)

for cmd in ("encrypt", "decrypt"):
    q = sub.add_parser(cmd)
    q.add_argument("input", help="Input image path")
    q.add_argument("output", help="Output image path")
    q.add_argument(
        "--transient",
        type=int,
        default=0,
        help="Number of initial chaotic steps to discard",
    )
    q.add_argument(
        "--scale",
        type=float,
        default=1e8,
        help="Scale factor for chaotic byte conversion",
    )

args = p.parse_args()

fn = encrypt_image if args.command == "encrypt" else decrypt_image

fn(
    args.input,
    args.output,
    transient_steps=args.transient,
    scale=args.scale,
)

print(f"Saved {args.command}ed image to {args.output}")
