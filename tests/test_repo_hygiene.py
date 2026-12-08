"""Shell scripts must use LF: Linux (Colab) rejects CRLF ('set: pipefail: invalid option name')."""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shell_scripts_have_no_crlf():
    for p in (ROOT / "scripts").glob("*.sh"):
        assert b"\r" not in p.read_bytes(), f"{p.name} has CRLF line endings"


def test_packaged_zip_has_no_crlf_in_text_files(tmp_path):
    out = tmp_path / "repo.zip"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "package_repo.py"), str(out)], check=True, capture_output=True)
    with zipfile.ZipFile(out) as z:
        for name in z.namelist():
            if name.endswith((".sh", ".py", ".yaml", ".md", ".toml", ".ipynb", ".txt")):
                assert b"\r" not in z.read(name), f"{name} has CRLF in the zip"
        assert any(n.endswith("scripts/run_all.sh") for n in z.namelist())
