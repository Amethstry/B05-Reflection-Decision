#!/usr/bin/env python3
"""Extract and verify the organizer-provided B05 selftest zip.

The official JSON files are intentionally not committed to the public repo.
Pass the zip received through the team's approved channel.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

EXPECTED = {
    "scene1_0_50_20.json",
    "scene1_1_40_30.json",
    "scene1_2_50_20.json",
    "scene1_3_50_20.json",
    "scene1_4_50_20.json",
    "scene2_0_500_200.json",
    "scene2_1_400_300.json",
    "scene2_2_500_200.json",
    "scene2_3_500_200.json",
    "scene2_4_500_200.json",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path, help="official selftest zip")
    parser.add_argument("--target", type=Path, default=Path("data/selftest"))
    parser.add_argument("--force", action="store_true", help="overwrite existing JSON files")
    args = parser.parse_args()

    if not args.zip.is_file():
        parser.error(f"zip not found: {args.zip}")
    args.target.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.zip) as archive:
        found = {}
        for info in archive.infolist():
            name = Path(info.filename).name
            if name in EXPECTED:
                if name in found:
                    parser.error(f"duplicate scene file in zip: {name}")
                found[name] = info
        missing = EXPECTED - found.keys()
        if missing:
            parser.error("zip is missing: " + ", ".join(sorted(missing)))
        for name, info in sorted(found.items()):
            target = args.target / name
            if target.exists() and not args.force:
                parser.error(f"target exists: {target}; use --force to overwrite")
            target.write_bytes(archive.read(info))

    print(f"SETUP_OK {len(EXPECTED)} files in {args.target}")
    for name in sorted(EXPECTED):
        path = args.target / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(name, path.stat().st_size, digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
