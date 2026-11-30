import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_llm_rank_fake(tmp_path):
    r = subprocess.run([sys.executable, "scripts/llm_rank.py", "--fake", "--n", "80", "--target", "layers.3.mlp_in",
                        "--rho", "0.1", "--batch", "8", "--cache", str(tmp_path / "none.json"), "--out", str(tmp_path / "r")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "RANK_OK" in r.stdout and (tmp_path / "r.png").exists()
