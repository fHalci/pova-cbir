"""Create the IS BUT submission ZIP archive for the POVa project."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import zipfile


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = "xkosce01_pova_project.zip"
REPORT_REL_PATH = "latex/report.pdf"


def git_ls_files(repo_root: Path, args: list[str]) -> list[str]:
    """Run `git ls-files -z` with the given flags and return POSIX relative paths."""
    proc = subprocess.run(
        ["git", "ls-files", "-z", *args],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    raw = proc.stdout.decode("utf-8")
    return [Path(p).as_posix() for p in raw.split("\0") if p]


def collect_submission_files(
    repo_root: Path, include_result_pngs: bool = False
) -> list[tuple[Path, str]]:
    """Collect non-gitignored files and map `latex/report.pdf` to `report.pdf`."""
    candidates = git_ls_files(repo_root, ["--cached", "--others", "--exclude-standard"])
    ignored_tracked = set(
        git_ls_files(repo_root, ["--cached", "--ignored", "--exclude-standard"])
    )

    self_name = Path(__file__).name
    entries: list[tuple[Path, str]] = []
    report_included = False

    for rel in candidates:
        if rel in ignored_tracked:
            continue
        src = repo_root / rel
        if not src.is_file():
            continue

        if rel == ".gitignore" or rel == self_name or rel.lower().endswith(".zip"):
            continue

        if rel.startswith("latex/"):
            if rel == REPORT_REL_PATH:
                entries.append((src, "report.pdf"))
                report_included = True
            continue

        if not include_result_pngs and rel.startswith("results/") and rel.lower().endswith(".png"):
            continue

        entries.append((src, rel))

    if not report_included:
        raise FileNotFoundError(
            f"Missing required report PDF: {repo_root / REPORT_REL_PATH}"
        )

    entries.sort(key=lambda item: item[1])
    return entries


def warn_if_report_stale(repo_root: Path) -> None:
    """Warn if any `.tex` or `.bib` file in `latex/` is newer than `latex/report.pdf`."""
    report_path = repo_root / REPORT_REL_PATH
    if not report_path.is_file():
        return
    report_mtime = report_path.stat().st_mtime
    latex_dir = repo_root / "latex"
    stale_sources = [
        p.name
        for p in sorted(latex_dir.iterdir())
        if p.is_file() and p.suffix in {".tex", ".bib"} and p.stat().st_mtime > report_mtime
    ]
    if stale_sources:
        print(
            f"WARNING: {REPORT_REL_PATH} is older than: {', '.join(stale_sources)}. "
            "Rebuild the PDF before submitting if needed.",
            file=sys.stderr,
        )


def categorize(arcname: str) -> str:
    """Return display category for an archive member."""
    if arcname == "report.pdf":
        return "Report"
    if arcname.endswith(".py"):
        return "Python scripts"
    if arcname.startswith("results/"):
        return "Results"
    if arcname in {"README.md", "requirements.txt"}:
        return "Docs/Config"
    return "Other"


def print_summary(entries: list[tuple[Path, str]], output_path: Path, dry_run: bool) -> None:
    """Print grouped summary of included files and archive size."""
    groups: dict[str, list[tuple[Path, str]]] = {
        "Report": [],
        "Docs/Config": [],
        "Python scripts": [],
        "Results": [],
        "Other": [],
    }
    for src, arcname in entries:
        groups[categorize(arcname)].append((src, arcname))

    for group_name, items in groups.items():
        if not items:
            continue
        group_bytes = sum(src.stat().st_size for src, _ in items)
        print(f"\n[{group_name}] ({len(items)} files, {group_bytes / 1024:.1f} KB)")
        for src, arcname in items:
            print(f"  {arcname} ({src.stat().st_size / 1024:.1f} KB)")

    total_raw = sum(src.stat().st_size for src, _ in entries)
    print(f"\nTotal files: {len(entries)} (uncompressed: {total_raw / (1024 * 1024):.2f} MB)")
    if dry_run:
        print(f"Dry run: archive not written ({output_path}).")
    else:
        zip_size = output_path.stat().st_size
        print(
            f"Created: {output_path} "
            f"({zip_size / 1_000_000:.2f} MB / {zip_size / (1024 * 1024):.2f} MiB, {zip_size:,} bytes)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Package the POVa IS BUT submission zip (respecting .gitignore, keeping only latex/report.pdf)."
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help=f"Output zip file path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--include-result-pngs",
        action="store_true",
        help="Also include results/*.png plots (omitted by default to stay under IS BUT's 5 MB limit).",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=5.0,
        help="Maximum allowed archive size in decimal MB (default: 5.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be archived without writing the zip.",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path

    try:
        entries = collect_submission_files(
            REPO_ROOT, include_result_pngs=args.include_result_pngs
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    warn_if_report_stale(REPO_ROOT)

    if not args.dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(
            output_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as zf:
            for src, arcname in entries:
                zf.write(src, arcname=arcname)

    print_summary(entries, output_path, args.dry_run)

    if not args.dry_run:
        zip_size = output_path.stat().st_size
        max_bytes = int(args.max_mb * 1_000_000)
        if zip_size > max_bytes:
            print(
                f"ERROR: Archive size ({zip_size:,} bytes) exceeds limit of {args.max_mb:.2f} MB ({max_bytes:,} bytes).",
                file=sys.stderr,
            )
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
