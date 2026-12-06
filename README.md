# MBPP Prompting Strategy Benchmark

This project compares three LLM prompting workflows on the sanitized test split of the [Mostly Basic Python Problems (MBPP)](https://huggingface.co/datasets/google-research-datasets/mbpp) dataset. It runs generated Python solutions against each task's tests and records accuracy, token use, and generation time.

## Prompting setups

- **A — Single agent:** Generate code directly from the task.
- **B — Plan then code:** The same agent first writes a plan, then implements it in the same conversation.
- **C — Planner and coder:** A planner creates a plan, which a separate coder agent receives along with the task.

The configured models are Qwen2.5-Coder-1.5B-Instruct (`qwen`) and Llama-3.2-1B-Instruct (`llama`). Generation uses greedy decoding by default. Llama is a gated Hugging Face model; accept its license and authenticate with Hugging Face before downloading it.

## Requirements

- Python 3
- A CUDA-capable NVIDIA GPU for model generation
- PyTorch installed with CUDA support compatible with your system
- Python packages: `transformers`, `datasets`, `huggingface_hub`, `pandas`, and `matplotlib`
- Slurm and the `nvidia/latest` module when using the supplied cluster job scripts

Install the Python packages in your environment, choosing the appropriate PyTorch build for your GPU:

```bash
python -m pip install torch transformers datasets huggingface_hub pandas matplotlib
```

## Prepare data and model cache

The supplied Slurm scripts expect an environment at `~/mbpp_env` and a shared Hugging Face cache at `/scratch/vep66zip/hf_cache`. Adjust those paths in the scripts for your cluster. Download the dataset and models from a machine with internet access:

```bash
source ~/mbpp_env/bin/activate
export HF_HOME=/scratch/vep66zip/hf_cache
python download.py
```

`download.py` fetches the sanitized MBPP dataset and both model snapshots. If you do not have access to Llama, remove it from `common.MODELS` or run only `qwen`.

## Run a benchmark

Run one setup directly on a GPU:

```bash
python run_setup.py A 1 20 qwen
```

Arguments are `SETUP [RUN] [N_TASKS] [MODEL]`. Setups are `A`, `B`, or `C`; run defaults to `1`, task count to `20`, and model to `qwen`. The script selects a deterministic subset of the dataset and writes detailed JSON Lines logs to `logs/` and compact per-task results to `logs/simple/`.

For Slurm, create the output directory before submitting:

```bash
mkdir -p logs/slurm
sbatch run_setup.sh A 1 20 qwen
```

Run all setups for both models (one run of 20 tasks each by default):

```bash
sbatch run_all.sh 1 20
```

Optional `run_all.sh` arguments are `RUN [N_TASKS] [MODELS]`; for example, `sbatch run_all.sh 2 20 llama` runs all three setups with Llama only. Job scripts set Hugging Face offline mode, so download the dataset and models into the configured cache beforehand.

## Analyze results

After benchmark jobs finish, run either analysis script from the repository root; neither requires a GPU:

```bash
python summarize.py
python plot_pass1.py
```

Both scripts read `logs/*.json` and write reports to `results/`. By default, they include runs 1–3 and up to the first 20 tasks per run. This selection is configured by `RUNS` and `N_TASKS` near the top of each script. Outputs include CSV summaries, `results/summary.md`, and PNG charts.

## Checks

The runner checks can be exercised without a GPU (the MBPP dataset must be available or downloadable):

```bash
python test_runner.py
```

To check that the models load and generate a sample on a GPU:

```bash
python test_generate.py qwen
```

`test_generate.py` accepts one or more model names; without arguments it tries both configured models.

## Project layout

| File or directory | Purpose |
| --- | --- |
| `common.py` | Model configuration, loading, and generation helpers |
| `setups.py` | Definitions of prompting setups A, B, and C |
| `runner.py` | Model-output extraction and isolated MBPP test execution |
| `run_setup.py` | Runs one setup/model combination and records results |
| `download.py` | Downloads the dataset and model files into the Hugging Face cache |
| `run_setup.sh`, `run_all.sh` | Slurm job scripts |
| `summarize.py`, `plot_pass1.py` | Summary tables and charts |
| `logs/` | Detailed and compact benchmark run logs |
| `results/` | Generated summaries, CSV files, and charts |
