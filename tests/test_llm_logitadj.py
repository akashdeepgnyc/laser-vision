import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_llm_logitadj_fake(tmp_path):
    r = subprocess.run([sys.executable, "scripts/llm_logitadj.py", "--fake", "--n", "40", "--target", "layers.3.mlp_in",
                        "--rho", "0.1", "--batch", "8", "--out", str(tmp_path / "la")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "LOGITADJ_OK" in r.stdout and (tmp_path / "la_summary.json").exists()
