# 02456 Project 3: CYP inhibition (group 4)

Predicting CYP inhibition from molecules. Models: a molecular-feature baseline, ATOM-JEPA, ChemBERTa and MoLFormer XL.

## Layout

- `z_starter_code/` all code, models, configs, `finetune.py`
- `notebooks/` data overview and baseline exploration
- `results/`, `part4_results/` committed metrics and histories
- `scripts/` `sweep.sh`, `collect.py`, `save_run.sh`
- `02456-2026-project-3-cyp.pdf` project description

## Setup

```bash
cd z_starter_code
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.6.0
python -m pip install -r requirements.txt -r ../requirements-analysis.txt
python prepare_data.py --out data --workers 8 --seed 42
python finetune.py model=morgan_mlp task=regression train.epochs=2 device=cpu
```

split 70/15/15.

## Rules

Always seed 42, and never re-run `prepare_data.py` with other settings.

Select on validation. Test is for the final comparison only.

## Who did what

| Part | Who |
|---|---|
| 1 and 2, data and baseline | Gustav |
| 3, freezing strategies | Oscar |
| 3, readout architectures | Andreas |
| 3, combining freezing and readout | Andreas and Oscar |
| 4, ChemBERTa | Ashwath |
| 4, MoLFormer XL | Gustav |
| 5, final comparison | Gustav |
