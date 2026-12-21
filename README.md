# SENSE-MoE

SENSE-MoE detects malicious flows with four independent experts and adjusts their weights using graph-level and flow-level drift.

## Setup

Use Python 3.10 in a clean environment. Run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

Download these **NetFlow v3** archives from the [University of Queensland](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) and place them in `data/raw/` without extracting them.

- `NF-UNSW-NB15-v3.zip`
- `NF-ToN-IoT-v3.zip`
- `NF-CSE-CIC-IDS2018-v3.zip`
- `NF-BoT-IoT-v3.zip`

## Run

```bash
python prepare.py
python main.py train
python main.py test
```

Preparation writes six benchmarks to `data/processed/`. Training saves one model per benchmark and seed (42, 100, 202) to `checkpoints/`. Testing reuses each model across seven settings, prints the SENSE-MoE rows of Tables I–III in paper order, and writes all 126 records to `outputs/results.csv`.

For a single run, use both selectors. The device defaults to CUDA when available. Pass `--device cpu` to use the CPU.

```bash
python main.py train --dataset ton_iot --seed 42
python main.py test --dataset ton_iot --seed 42
```

This test writes `outputs/ton_iot_42.csv` and prints only that run's metrics.
