# Running training and heavy evaluation online (free GPUs)

Nothing heavy runs on your laptop. The notebook clones this public repo, so it needs **no
secret**: API keys and the Hugging Face token stay on your machine.

What the online run does (`notebooks/train_kaggle.ipynb`, same steps in `train_colab.ipynb`):

1. `python -m training.make_pairs`: split articles into train/val/test, build pairs (no LLM call: questions are cached).
2. `python -m training.finetune_embedder`: fine-tune `multilingual-e5-small` (MNRL, 3 epochs), log loss and before/after metrics.
3. `python -m src.ingest` twice: FAISS indexes for the base and the fine-tuned model.
4. `python -m src.eval_retrieval`: the retrieval table (query rewrites are replayed from `data/llm_cache.json`).
5. Copy `results/`, `models/`, `index/`, `splits.json` to the output folder.

## Option A - Kaggle (automatic, from your terminal)

One-time setup:
1. Kaggle account with **phone verification** (required for GPUs): kaggle.com > Settings > Phone verification.
2. API token: kaggle.com > Settings > API > *Generate New Token*; save it to `~/.kaggle/access_token`
   (or set `KAGGLE_API_TOKEN`). Check with `kaggle kernels list --mine`.
3. `HF_TOKEN` (write access) in `.env`, and `embedding.finetuned_model` in `config.yaml` set to `<your HF user>/<model name>`.

Run:
```bash
git push origin dev                          # the notebook clones the dev branch
python -m training.run_online kaggle
```
This writes `training/kaggle/kernel-metadata.json` (GPU on, internet on), runs `kaggle kernels push`,
polls `kaggle kernels status` every minute, downloads `kaggle kernels output` into `kaggle_output/`,
then copies results and indexes into the repo and uploads the model to the Hugging Face Hub.
You can watch the run at `https://www.kaggle.com/code/<your user>/mrlawful-finetune-embedder`.

## Option B - Google Colab (manual fallback)

1. Open https://colab.research.google.com > *File* > *Open notebook* > *GitHub* tab, paste the repo URL,
   choose `notebooks/train_colab.ipynb`.
2. *Runtime* > *Change runtime type* > **T4 GPU** > Save.
3. *Runtime* > **Run all**. About 10-15 minutes. The last cell downloads `mrlawful_output.zip`.
4. On your machine: unzip it and run `python -m training.run_online collect <unzipped folder>`
   (copies results + indexes into the repo and uploads the model to the HF Hub).

## After the online run (local, light)

```bash
python -m src.eval_generation        # LLM answers + LLM judge, ~600 cached API calls
python -m src.ask "..."              # now uses the fine-tuned index
```
