# Reproducing the official action anticipation study

Run from the project root on Linux. The full queue supports CPU and CUDA. Each segmenter's configuration records its training device.
Install the project dependencies and obtain the dataset features, labels and official splits.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.download --datasets breakfast 50salads
python -m segmentation.verify --dataset breakfast --require-features
python -m segmentation.verify --dataset 50salads --require-features
python -m unittest discover -s tests -t .
```

Start or resume the full GPU study from the laptop's Ubuntu terminal with the same command.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -u -m experiments.research --device cuda --take-over
```

The launcher runs a CUDA operation before requesting the live CPU queue's checkpoint.
It lets exports and scoring finish when they are already in progress. During training,
it resumes from a saved epoch. The unfinished portion of the current epoch can be replayed.
The handoff records the checkpoint checksum and number of CPU epochs under
`results/final/handoffs/`. Completed phases retain their original device records.
For a partially completed phase, the queue checks archived predictions against the model,
observation inputs and scores, then runs missing evaluations. GPU and CPU arithmetic can
give different numerical results on the remaining work.

All remaining segmenters and anticipators train and predict on CUDA. Data preparation,
bootstrap statistics, figures and report generation use the CPU. Follow the per-phase logs
in `results/cross-split/logs/`. For the CPU-only workflow, run the command below.

```bash
mkdir -p results/final/logs
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 \
    nice -n 10 .venv/bin/python -B -m experiments.research >> results/final/logs/queue.log 2>&1
```

The runner creates subject-disjoint tuning folds, selects settings with seed 0, and evaluates
the five methods with seeds 0–4 on every official split. Matching completed stages are reused.
After the experiments, it checks each official score against saved predictions, recomputes
subject-paired intervals across splits, and generates the tables and figures in `results/final/analysis`.
It then runs the test suite, writes `results/final/release/REPORT.md`, and assembles
`results/final/release/study.zip` for local review. Each stage records input and output checksums.
Inside the review ZIP the supplied tables and manuscript are under `reference/final`.
Running the command from its extracted root creates a new `results` directory for comparison.

The two local timeline figures use the first video in sorted order from each dataset's first
official test split, training seed 0, a 20% observation and a 50% forecast. The review ZIP
contains aggregate scores and code. Individual videos, features, labels, timelines and weights
stay in the training workspace. [Methods and evaluation protocol](PROTOCOL.md)

## GPU workers

From an Ubuntu terminal on the GPU host, pretrain the five Breakfast split 3 segmenters alongside
the CPU queue. The first line identifies the CUDA device. Each segmenter saves an epoch checkpoint.
Rerunning the command resumes interrupted work. The main queue and the GPU worker take a lock for
each model and reuse compatible completed weights. The main queue exports labels and scores the
anticipators. GPU and CPU runs may produce different weights even with the same seed.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -u -m segmentation.run_split --dataset breakfast --split 3 --phase main --models-only --device cuda
```

For Kaggle, prepare the private input package from the project root. It includes the 30 training
videos' feature arrays and action labels for the split 2 tuning segmenters, their fold definitions,
the worker source and a checksum manifest.

```bash
.venv/bin/python -m experiments.kaggle_gpu prepare
```

1. Upload `results/gpu/50salads-inputs.zip` as a private Kaggle dataset.
2. Import [the notebook](50salads-gpu.ipynb) into a private Kaggle Notebook and attach that dataset through **Add Input**.
3. Select **Settings → Accelerator → GPU** and **Save Version → Save & Run All**. The notebook writes epoch checkpoints under `/kaggle/working/models`. To resume in a fresh session, attach the saved notebook outputs and copy their `models` directory back to `/kaggle/working/models` before running the training cell.
4. Download `50salads-models.zip` from the completed notebook outputs. From the local project root, run the command below, supplying the download path. The importer verifies the input and output checksums, fold membership, model configuration, all 50 logged epochs and weights before making the models available to the queue.

```bash
.venv/bin/python -m experiments.kaggle_gpu import ~/Downloads/50salads-models.zip
```

## Team review before distribution

Review the manuscript, evaluation code, attributions, dataset and code terms, and lecturer
requirements before approving a public release or submitting the work. Record approvals in
the team's tracker. The relevant upstream materials include the
[feature release](https://zenodo.org/records/3625992),
[MS-TCN code terms](https://github.com/yabufarha/ms-tcn/blob/master/LICENSE),
[anticipator code terms](https://github.com/yabufarha/anticipating-activities/blob/master/LICENSE),
[Breakfast dataset record](https://huggingface.co/datasets/Serrelab/breakfast-actions) and
[50Salads dataset record](https://doi.org/10.15132/10000120).
