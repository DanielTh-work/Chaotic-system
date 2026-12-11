import argparse
from getpass import getpass

from chaos_image_encryption.image_cipher import encrypt_image, decrypt_image
from chaos_image_encryption.key_material import generate_master_key, validate_master_key


def main():
    parser = argparse.ArgumentParser(
        description="Three-layer chaotic image encryption (research implementation)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("generate-key", help="Generate a random 256-bit master key")

    for command in ("encrypt", "decrypt"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("input", help="Input image path")
        command_parser.add_argument("output", help="Output image path")
        command_parser.add_argument(
            "--key",
            help="64-character hexadecimal key; omit to enter it without echo",
        )
        command_parser.add_argument("--transient", type=int, default=0)
        command_parser.add_argument("--scale", type=float, default=1e8)

    args = parser.parse_args()
    if args.command == "generate-key":
        print(generate_master_key())
        return

    supplied_key = args.key if args.key is not None else getpass("Master key (64 hex chars): ")
    try:
        master_key = validate_master_key(supplied_key)
    except ValueError as exc:
        parser.error(str(exc))

    operation = encrypt_image if args.command == "encrypt" else decrypt_image
    try:
        operation(
            args.input,
            args.output,
            master_key=master_key,
            transient_steps=args.transient,
            scale=args.scale,
        )
    except ValueError as exc:
        parser.error(str(exc))
    action = "encrypted" if args.command == "encrypt" else "decrypted"
    print(f"Saved {action} image to {args.output}")


if __name__ == "__main__":
    main()
