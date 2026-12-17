"""Run training + retrieval evaluation online, then bring the results home. Runs on YOUR machine.

    python -m training.run_online kaggle            # push notebook, wait, download, publish
    python -m training.run_online collect <folder>  # same last steps for a Colab output folder

Kaggle steps (all through the official `kaggle` CLI):
  1. write kernel-metadata.json (GPU on, internet on) next to notebooks/train_kaggle.ipynb
  2. `kaggle kernels push`, then poll `kaggle kernels status` every minute
  3. `kaggle kernels output` -> kaggle_output/
Publish steps:
  4. copy results/, data/splits.json and data/index/ (FAISS indexes) into the repo
  5. upload the fine-tuned model to the Hugging Face Hub with HF_TOKEN (from .env)
No secret ever goes to Kaggle: the notebook clones the public repo and needs no key.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src import config

ROOT = config.ROOT
KERNEL_DIR = ROOT / "training" / "kaggle"
SLUG = "mrlawful-finetune-embedder"


def kaggle(*args: str) -> str:
    """Run a kaggle CLI command and return its output."""
    done = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")  # Windows default codepage can't decode it
    if done.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{done.stdout}\n{done.stderr}")
    return done.stdout


def kaggle_user() -> str:
    return re.search(r"username:\s*(\S+)", kaggle("config", "view")).group(1)


def push_kernel(user: str) -> str:
    """Write the kernel folder (notebook + metadata) and push it. Returns 'user/slug'."""
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "notebooks" / "train_kaggle.ipynb", KERNEL_DIR / "train_kaggle.ipynb")
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "train_kaggle.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(kaggle("kernels", "push", "-p", str(KERNEL_DIR)))
    return meta["id"]


def wait(kernel: str, every: int = 60) -> str:
    """Poll until the kernel is complete / error / cancelled; return the final status."""
    start = time.time()
    while True:
        status = kaggle("kernels", "status", kernel).strip()
        print(f"[{(time.time() - start) / 60:5.1f} min] {status}", flush=True)
        if re.search(r"complete|error|cancel", status, re.I):
            return status
        time.sleep(every)


def collect(output: Path) -> None:
    """Copy results + indexes from an online run into the repo and upload the model."""
    out = next(output.rglob("results")).parent  # the folder that holds results/, models/, index/
    shutil.copytree(out / "results", ROOT / "results", dirs_exist_ok=True)
    shutil.copy(out / "splits.json", config.path("splits"))
    shutil.copytree(out / "index", config.path("index_dir"), dirs_exist_ok=True)
    model_dir = out / "models" / Path(config.load()["finetune"]["output_dir"]).name
    shutil.copytree(model_dir, ROOT / config.load()["finetune"]["output_dir"], dirs_exist_ok=True)
    (config.path("index_dir") / "finetuned" / "model.txt").write_text(
        config.load()["embedding"]["finetuned_model"], encoding="utf-8")
    upload_model(model_dir)


def upload_model(model_dir: Path) -> None:
    """Push the model folder (+ a short model card) to the HF Hub repo named in config.yaml."""
    import os

    from huggingface_hub import HfApi
    repo = config.load()["embedding"]["finetuned_model"]
    metrics = json.loads((ROOT / "results" / "finetune.json").read_text(encoding="utf-8"))
    card = (f"---\nlanguage: [fr, ar]\nlicense: mit\nbase_model: {metrics['base_model']}\n"
            "tags: [sentence-transformers, legal, tunisia, retrieval]\n---\n"
            f"# {repo.split('/')[1]}\n\n{metrics['base_model']} fine-tuned with MultipleNegativesRankingLoss "
            "on synthetic citizen questions (French, Arabic, Tunisian Derja, Arabizi) about Tunisian law "
            f"articles, for the MrLawful RAG assistant.\n\nTest MRR@10 (held-out articles): "
            f"{metrics['before']['test']['test_cosine_mrr@10']:.3f} -> {metrics['after']['test']['test_cosine_mrr@10']:.3f}\n\n"
            "Use the e5 prefixes `query: ` and `passage: `. Information only, not legal advice.\n")
    (model_dir / "README.md").write_text(card, encoding="utf-8")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=repo, commit_message="Upload fine-tuned embedder")
    print(f"model uploaded: https://huggingface.co/{repo}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("kaggle")
    col = sub.add_parser("collect")
    col.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.cmd == "collect":
        return collect(args.folder)
    kernel = push_kernel(kaggle_user())
    status = wait(kernel)
    dest = ROOT / "kaggle_output"
    print(kaggle("kernels", "output", kernel, "-p", str(dest)))
    if "complete" not in status.lower():
        sys.exit(f"Kaggle run did not complete ({status}); see the log in {dest}")
    collect(dest)


if __name__ == "__main__":
    main()
