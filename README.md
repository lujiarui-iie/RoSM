<h1 align="center">
  Evolving Without Disrupting the Privileged Teacher:<br>
  Role-Sensitivity Subspace Modulation for LLM Agent Self-Distillation
</h1>

<p align="center">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"/>
  <img src="https://img.shields.io/badge/Python-3.10_%7C_3.12-3776AB.svg" alt="Python"/>
  <img src="https://img.shields.io/badge/Framework-veRL_%2B_vLLM-00A67E.svg" alt="Framework"/>
  <img src="https://img.shields.io/badge/Benchmarks-ALFWorld_%C2%B7_WebShop_%C2%B7_Search--QA-F59E0B.svg" alt="Benchmarks"/>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#installation">Installation</a> •
  <a href="#running-experiments">Running Experiments</a> •
  <a href="#acknowledgements">Acknowledgements</a>
</p>

---

## Overview

On-policy self-distillation (OPSD) transfers step-level supervision from a privileged teacher conditioned on domain skills to a student sharing the same policy parameters $\theta$. Under shared parameters, however, direct joint optimization with reinforcement learning induces a **privileged teacher dilemma**: coupled distillation gradients perturb teacher-sensitive directions and degrade teacher supervision over multi-turn rollouts.

**RoSM** (**Role-Sensitivity Subspace Modulation**) resolves this conflict at the token-logit level. Over the teacher Top-K candidate support, RoSM performs orthogonal eigendecomposition on the relative logit Fisher matrix $F_{\mathrm{rel}} = F_T - F_S$ to separate teacher-sensitive directions with $\lambda_i > 0$ from low-sensitivity directions with $\lambda_i \le 0$. Using per-token standardized soft scaling $h_i \in [0, 1]$, RoSM attenuates OPSD gradients by $1 - h_i$ while complementarily amplifying GRPO gradients by $1 + h_i$ along teacher-sensitive directions, advancing student learning while sustaining continuous improvement of the privileged teacher.

![Overview of Role-Sensitivity Subspace Modulation (RoSM)](assets/rosm_overview.png)

---

## Installation

### 1. Base Environment

Create the base Conda environment for **ALFWorld** and **Search-QA** policy training:

```bash
conda create -n rosm python=3.12 -y
conda activate rosm

pip install vllm==0.11.0
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -e .
```

### 2. Benchmark Environments

Task-matched privileged skill banks are already included under [`skills/`](skills/) (`skills/alfworld`, `skills/webshop`, and `skills/search`). Follow the setup below for each benchmark you plan to run.

#### ALFWorld

Install the simulator inside `rosm` and download the PDDL & game assets (stored under `~/.cache/alfworld/`):

```bash
conda activate rosm
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
alfworld-download -f
```

#### WebShop

WebShop requires `Python <= 3.10`, so set up a dedicated Conda environment:

```bash
conda create -n rosm-webshop python=3.10 -y
conda activate rosm-webshop

# Build the WebShop simulator and product catalog
pushd agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
popd

# Install PyTorch, FlashAttention, this package, and vLLM
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install flash-attn==2.7.4.post1 --no-build-isolation
pip install -e .
pip install vllm==0.8.2
```
> *Note*: Dependency warnings from `spacy` / `weasel` regarding `typer` can be safely ignored.

#### Search-QA

1. **Install environment bindings and preprocess the QA dataset** (saved to `~/data/searchR1_processed_direct`):
   ```bash
   conda activate rosm
   pip install -e ./agent_system/environments/env_package/search/third_party
   pip install gym==0.26.2

   python examples/data_preprocess/preprocess_search_r1_dataset.py
   ```

2. **Create a separate Conda environment for the local FAISS-GPU E5 retriever** (occupies ~6 GB VRAM per GPU):
   ```bash
   conda create -n rosm-retriever python=3.10 -y
   conda activate rosm-retriever

   conda install numpy==1.26.4 -y
   pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
   pip install transformers datasets pyserini huggingface_hub uvicorn fastapi
   conda install faiss-gpu==1.8.0 -c pytorch -c nvidia -y
   ```

3. **Download the Wikipedia-18 E5 index and start the retrieval server** (listens on `http://0.0.0.0:8000/retrieve`):
   ```bash
   conda activate rosm-retriever
   local_dir=~/data/searchR1

   python examples/search/searchr1_download.py --local_dir $local_dir
   cat $local_dir/part_* > $local_dir/e5_Flat.index
   gzip -d $local_dir/wiki-18.jsonl.gz

   bash examples/search/retriever/retrieval_launch.sh > retrieval_server.log 2>&1 &
   ```

---

## Running Experiments

### RoSM Training

Run any training script below from the repository root:

| Benchmark | `Qwen2.5-3B-Instruct` | `Qwen2.5-7B-Instruct` | Privileged Skill Bank |
| :--- | :--- | :--- | :---: |
| **ALFWorld** | `bash examples/rosm_trainer/run_alfworld_3b.sh` | `bash examples/rosm_trainer/run_alfworld_7b.sh` | `skills/alfworld` |
| **WebShop** | `bash examples/rosm_trainer/run_webshop_3b.sh` | `bash examples/rosm_trainer/run_webshop_7b.sh` | `skills/webshop` |
| **Search-QA** | `bash examples/rosm_trainer/run_search_3b.sh` | `bash examples/rosm_trainer/run_search_7b.sh` | `skills/search` |

All scripts accept standard Hydra CLI overrides via `$@`, for example:

```bash
export WANDB_API_KEY=your_wandb_api_key

bash examples/rosm_trainer/run_alfworld_3b.sh \
    algorithm.rosm.topk=64 \
    algorithm.rosm.opsd_coef=0.01 \
    data.seed=0 \
    env.seed=0
```

### Reproduced Baselines

Unified training scripts for all compared baselines are organized under [`examples/`](examples/):

- **RL Baselines**: `examples/grpo_trainer/` (GRPO), `examples/skill_grpo_trainer/` (Skill-GRPO), `examples/gigpo_trainer/` (GiGPO)
- **Self-Distillation Baselines**: `examples/opsd_trainer/` (OPSD), `examples/grpo_opsd_trainer/` (GRPO+OPSD), `examples/pr_opd_trainer/` (PR-OPD), `examples/rlsd_trainer/` (RLSD), `examples/sdar_trainer/` (SDAR)
- **Teacher-Aware Baselines**: `examples/skillsd_trainer/` (Skill-SD), `examples/pi_distill_trainer/` (π-Distill)

---

## Acknowledgements

Our implementation is built upon open-source infrastructure from [veRL](https://github.com/volcengine/verl), [verl-agent](https://github.com/langfengQ/verl-agent), and [SDAR](https://github.com/ZJU-REAL/SDAR). We sincerely thank the authors for making their codebases publicly available.

## License

This repository is released under the [Apache-2.0 License](LICENSE).
