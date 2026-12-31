import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from russian_ai.utils import sha256_file


def main():
    parser = argparse.ArgumentParser(description="Write a SHA-256 manifest for local model/data files.")
    parser.add_argument("--roots", nargs="+", default=["artifacts", "data/processed", "checkpoints"])
    parser.add_argument("--output", default="SHA256SUMS")
    args = parser.parse_args()

    output = Path(args.output)
    files = []
    for root_name in args.roots:
        root = Path(root_name)
        if root.exists():
            files.extend(
                path for path in root.rglob("*")
                if path.is_file() and not path.name.endswith(".sha256")
            )
    files = sorted(set(files))
    lines = [f"{sha256_file(path)}  {path.as_posix()}" for path in files if path != output]
    output.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Recorded {len(lines)} SHA-256 checksums in {output}")


if __name__ == "__main__":
    main()
