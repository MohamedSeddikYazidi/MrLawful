"""Retrain the embedding model on Kaggle (GPU) from data/finetune/pairs.jsonl, fully automatic.

    python scripts/kaggle_retrain.py

1. uploads pairs.jsonl as a private Kaggle dataset (<user>/tn-law-pairs-v2, new version if it exists)
2. pushes finetune/kaggle_kernel_v2/train_kaggle_v2.ipynb as a private GPU notebook and waits
3. downloads the output and installs the model in models/tn-law-e5-finetuned-v2/

Credentials: kaggle.json in this folder, in ..\\HR\\ (the sibling project), or %USERPROFILE%\\.kaggle\\.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "finetune" / "pairs.jsonl"
DS_DIR = ROOT / "finetune" / "kaggle_dataset_v2"
KERNEL_DIR = ROOT / "finetune" / "kaggle_kernel_v2"
OUT = ROOT / "models" / "kaggle_output_v2"
MODEL = ROOT / "models" / "tn-law-e5-finetuned-v2"
DS_SLUG, KERNEL_SLUG = "tn-law-pairs-v2", "tn-law-e5-finetune-v2"


def env() -> dict:
    e = dict(os.environ)
    for d in (ROOT, ROOT.parent / "HR", Path.home() / ".kaggle"):
        if (d / "kaggle.json").exists():
            e["KAGGLE_CONFIG_DIR"] = str(d)
            return e
    sys.exit("No kaggle.json found (kaggle.com -> Settings -> API -> Create Legacy API Key).")


def user() -> str:
    return json.loads((Path(env()["KAGGLE_CONFIG_DIR"]) / "kaggle.json").read_text())["username"]


def kaggle(*args: str, check: bool = True) -> str:
    # Run the CLI through python.exe: Windows Smart App Control blocks the unsigned kaggle.exe launcher.
    if subprocess.run([sys.executable, "-c", "import kaggle.cli, six"], capture_output=True,
                      env=env()).returncode:
        print("Installing the Kaggle CLI ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle", "six"], check=True)
    launcher = "import sys; from kaggle.cli import main; sys.argv = ['kaggle'] + sys.argv[1:]; main()"
    r = subprocess.run([sys.executable, "-c", launcher, *args], capture_output=True, text=True, env=env())
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def upload_dataset() -> str:
    ds = f"{user()}/{DS_SLUG}"
    DS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(PAIRS, DS_DIR / "pairs.jsonl")
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(
        {"title": DS_SLUG, "id": ds, "licenses": [{"name": "CC0-1.0"}]}, indent=1))
    exists = "ready" in kaggle("datasets", "status", ds, check=False).lower()
    print(kaggle("datasets", "version", "-p", str(DS_DIR), "-m", "pairs rebuilt, eval set held out")
          if exists else kaggle("datasets", "create", "-p", str(DS_DIR)))
    for _ in range(40):  # wait until Kaggle has processed the upload
        time.sleep(15)
        if "ready" in kaggle("datasets", "status", ds, check=False).lower():
            return ds
    sys.exit("The dataset upload is still processing: run the script again in a few minutes.")


def train(ds: str) -> str:
    kid = f"{user()}/{KERNEL_SLUG}"
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps({
        "id": kid, "title": KERNEL_SLUG, "code_file": "train_kaggle_v2.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [ds], "competition_sources": [], "kernel_sources": []}, indent=1))
    print(kaggle("kernels", "push", "-p", str(KERNEL_DIR)))
    print(f"Training: https://www.kaggle.com/code/{kid}", flush=True)
    t0 = time.time()
    while True:
        time.sleep(60)
        st = kaggle("kernels", "status", kid, check=False).strip()
        print(f"[{(time.time() - t0) / 60:5.1f} min] {st}", flush=True)
        if "complete" in st.lower():
            return kid
        if "error" in st.lower() or "cancel" in st.lower():
            sys.exit("The Kaggle run failed: open the link above -> Logs.")
        if time.time() - t0 > 3 * 3600:
            sys.exit("Still running after 3 h: check the link above.")


def download(kid: str) -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    print(kaggle("kernels", "output", kid, "-p", str(OUT)))
    src = OUT / "tn-law-e5-finetuned-v2"
    if not (src / "config.json").exists():
        z = OUT / "tn-law-e5-finetuned-v2.zip"
        if not z.exists():
            sys.exit(f"model not found in the Kaggle output ({OUT})")
        src = OUT / "unzipped"
        zipfile.ZipFile(z).extractall(src)
    shutil.rmtree(MODEL, ignore_errors=True)
    shutil.copytree(src, MODEL)
    print(f"Model ready in {MODEL}")


if __name__ == "__main__":
    if (MODEL / "config.json").exists() and "--force" not in sys.argv:
        sys.exit(f"{MODEL} already exists (use --force to retrain).")
    download(train(upload_dataset()))
