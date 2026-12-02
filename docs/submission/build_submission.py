#!/usr/bin/env python3
"""Build and check the official B05 code and proposal ZIPs.

The code package is built from dev/.  The proposal package must already be
laid out as:
  <team>_方案/
    <team>_Scene/*.json
    <team>_红蓝对抗场景描述.pdf
    <team>_反思式决策解决方案.pdf
    <team>_答辩汇报片.pptx
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT / "dev"
sys.path.insert(0, str(DEV))
from tests.check_submission import check_code, check_materials  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_file(zf: zipfile.ZipFile, path: Path, arcname: str) -> None:
    if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
        zf.write(path, arcname)


def build_code(team: str, version: str, out_dir: Path) -> Path:
    path = out_dir / f"{team}_代码_{version}.zip"
    if path.exists():
        path.unlink()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name in ("Dockerfile", "run.sh", "requirements.txt", "README.md", ".dockerignore"):
            add_file(zf, DEV / name, name)
        for item in sorted((DEV / "src").rglob("*")):
            add_file(zf, item, item.relative_to(DEV).as_posix())
    return path


def build_materials(team: str, materials_dir: Path, out_dir: Path) -> Path:
    source = materials_dir / f"{team}_方案"
    if not source.is_dir():
        raise FileNotFoundError(f"missing proposal directory: {source}")
    path = out_dir / f"{team}_方案.zip"
    if path.exists():
        path.unlink()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for item in sorted(source.rglob("*")):
            if item.is_file():
                zf.write(item, (Path(f"{team}_方案") / item.relative_to(source)).as_posix())
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-name", required=True, help="official team name")
    parser.add_argument("--version", required=True, help="version, for example v1.0")
    parser.add_argument("--materials-dir", type=Path, help="directory containing <team>_方案/")
    parser.add_argument("--intro", type=Path, help="final introduction file (optional, checked only)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission")
    args = parser.parse_args()

    if any(part in args.team_name for part in ("/", "\\", ":", "..")):
        parser.error("team name must not contain path separators")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    code = build_code(args.team_name, args.version, args.out_dir)
    code_issues = check_code(code)
    print("CODE", code)
    print("CODE_SHA256", sha256(code))
    print("CODE_ISSUES", code_issues)

    material_issues = []
    materials = None
    if args.materials_dir:
        try:
            materials = build_materials(args.team_name, args.materials_dir, args.out_dir)
        except FileNotFoundError as exc:
            material_issues.append(str(exc))
        else:
            material_issues.extend(check_materials(materials))
            with zipfile.ZipFile(materials) as zf:
                names = zf.namelist()
            if not any(name.endswith("答辩汇报片.pptx") for name in names):
                material_issues.append("方案包缺少答辩汇报片 PPTX。")
            print("MATERIALS", materials)
            print("MATERIALS_SHA256", sha256(materials))
    else:
        material_issues.append("未提供 --materials-dir，方案包未构建。")

    intro_issue = None
    if args.intro:
        if not args.intro.is_file() or args.intro.stat().st_size == 0:
            intro_issue = "成果简介文件不存在或为空。"
        else:
            text = args.intro.read_text(encoding="utf-8", errors="replace")
            if len(text) > 1500:
                intro_issue = f"成果简介 {len(text)} 字，超过 1500 字限制。"
            else:
                print("INTRO", args.intro, "chars", len(text))
    else:
        intro_issue = "未提供 --intro，成果简介未检查。"

    issues = list(code_issues) + material_issues + ([intro_issue] if intro_issue else [])
    if issues:
        print("NOT_READY")
        for issue in issues:
            print("-", issue)
        return 1
    print("READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
