"""Terminal menu and command-line entry point."""

import argparse
import sys
from pathlib import Path

from compress import compress
from decompress import decompress


def _prompt_path(
    prompt: str, default: str | None = None, extension: str | None = None
) -> Path:
    if default is not None:
        prompt = f"{prompt} [{default}]"
    value = input(prompt).strip().strip('"') or default
    if not value:
        raise ValueError("A file path cannot be empty.")
    path = Path(value)
    if extension and not path.name.lower().endswith(extension.lower()):
        path = path.with_name(path.name + extension)
    return path


def _positive_number(prompt: str) -> int:
    try:
        value = int(input(prompt))
    except ValueError as error:
        raise ValueError("Please enter a whole number.") from error
    if value < 1:
        raise ValueError("Please enter a number greater than zero.")
    return value


def _run_menu() -> None:
    print("\n=== Block Vector Quantization ===")
    print("1. Compress an image")
    print("2. Decompress an image")
    choice = input("Choose an option (1 or 2): ").strip()

    if choice == "1":
        image = _prompt_path("Image file: ")
        codebook = _prompt_path("Codebook name (.txt added)", "codebook", ".txt")
        stream = _prompt_path("Compressed name (.bin added)", "compressed", ".bin")
        ratio, original_size, output_size = compress(
            image,
            codebook,
            stream,
            _positive_number("Block height: "),
            _positive_number("Block width: "),
            _positive_number("Codebook vectors: "),
        )
        print(f"Original: {original_size} bytes; outputs: {output_size} bytes")
        print(f"Compression ratio: {ratio:.3f}:1")
    elif choice == "2":
        codebook = _prompt_path("Codebook name (.txt added)", "codebook", ".txt")
        stream = _prompt_path("Compressed name (.bin added)", "compressed", ".bin")
        output = _prompt_path("Output image file: ")
        decompress(codebook, stream, output)
        print(f"Decompressed image saved to {output}")
    else:
        raise ValueError("Choose 1 to compress or 2 to decompress.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Block vector quantization.")
    commands = parser.add_subparsers(dest="command", required=True)
    encoder = commands.add_parser("compress", help="compress an image")
    encoder.add_argument("image", type=Path)
    encoder.add_argument("codebook", type=Path, help="text file containing JSON")
    encoder.add_argument("stream", type=Path, help="packed binary file")
    encoder.add_argument("--block-height", type=int, default=2)
    encoder.add_argument("--block-width", type=int, default=2)
    encoder.add_argument("--codebook-size", type=int, default=16)
    decoder = commands.add_parser("decompress", help="decompress an image")
    decoder.add_argument("codebook", type=Path)
    decoder.add_argument("stream", type=Path)
    decoder.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    try:
        if not arguments:
            _run_menu()
            return 0
        args = _parser().parse_args(arguments)
        if args.command == "compress":
            ratio, original_size, output_size = compress(
                args.image,
                args.codebook,
                args.stream,
                args.block_height,
                args.block_width,
                args.codebook_size,
            )
            print(f"Original: {original_size} bytes; outputs: {output_size} bytes")
            print(f"Compression ratio: {ratio:.3f}:1")
        else:
            decompress(args.codebook, args.stream, args.output)
            print(f"Decompressed image saved to {args.output}")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
