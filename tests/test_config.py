import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(code, env_extra):
    env = {**os.environ, **env_extra}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_preprocess_reads_env():
    code = "import preprocess as P; print(P.OUT.name, P.OFI_VARIANT)"
    assert _run(code, {"QU_PROCESSED_DIR": str(ROOT / "processed_x"), "QU_OFI_VARIANT": "cont"}) == "processed_x cont"


def test_fv_analysis_uses_dataset_src():
    code = "import dataset, fv_analysis; print(fv_analysis.SRC == dataset.SRC)"
    assert _run(code, {}) == "True"


def test_invalid_ofi_variant_fails():
    env = {**os.environ, "QU_OFI_VARIANT": "Cont"}
    out = subprocess.run([sys.executable, "-c", "import preprocess"], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    assert out.returncode != 0
