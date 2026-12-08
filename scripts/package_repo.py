"""Zip the repo for upload to Google Drive / Colab (this folder is not a git repo), excluding environments, data,
caches, run outputs and logs. Text files are written with LF line endings: Linux rejects CRLF in shell scripts.
Usage: python scripts/package_repo.py [out.zip]"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".venv", "data", "runs", "outputs", "__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints", "assets", "results"}
EXCLUDE_SUFFIX = {".pt", ".pth", ".ckpt", ".safetensors", ".zip", ".pyc"}
TEXT_SUFFIX = {".sh", ".py", ".yaml", ".yml", ".md", ".txt", ".toml", ".json", ".ipynb"}
CRLF, LF = b"\r\n", b"\n"


def keep(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS or part.startswith("runs") or part.endswith(".egg-info") for part in rel.parts):
        return False
    if path.suffix in EXCLUDE_SUFFIX or ("log" in path.name.lower() and path.suffix == ".txt"):
        return False
    return path.name not in {".env"} and not path.name.endswith(".pem") and not path.name.startswith("credentials")


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "variantshift_repo.zip"
    files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and keep(p) and p != dest]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            data = p.read_bytes()
            if p.suffix in TEXT_SUFFIX:
                data = data.replace(CRLF, LF)
            z.writestr("variantshift_repo/" + p.relative_to(ROOT).as_posix(), data)
    print(f"{len(files)} files -> {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
