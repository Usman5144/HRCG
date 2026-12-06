# HRCG: Human-Reference Cross-Order Gain

This archive is aligned with the final seven-generator Reddit/XSum evaluation
reported in our AAAI 2027 paper **Training-Free Detection of
LLM-Generated Text via Human-Reference Cross-Order Gain**.

## Final evaluation scope

- Datasets: Reddit ELI5 and XSum
- Generators: Claude-3-Haiku, DeepSeek-v3, Gemini-2.5-Pro,
  GPT-3.5-Turbo, GPT-4, GPT-4-Turbo, and Qwen3-235B-A22B
- Conditions: 14 dataset-generator pairs
- Per condition: 150 human and 150 AI rows
- Total: 4,200 condition-level records
- HRCG-S: rho=0.25, k=100, selected on a separate Writing development set
- Score orientation: larger values indicate stronger AI evidence globally;
  directions are never reversed per dataset or generator

## Included

- `scripts/hrcg_final_main.py`: full text-to-score HRCG/HRCG-S implementation
- `scripts/hrcg_matched768_fairness_audit.py`: optional 768-token audit
- `scripts/verify_hrcgs_neighborhood_stats.py`: calibration-neighborhood verifier
- `scripts/reproduce_paper_results.py`: validates and reproduces the paper-facing
  aggregate, component, order-pair, length, and calibration results from the
  included numerical tables
- `results/hrcg_all_scores.csv.gz`: 4,200 per-record numerical feature/score rows
  with hashes but no raw text
- `results/human_null_calibration_10000.csv.gz`: human-only calibration features
- condition-, dataset-, generator-, overall-, component-, order-pair-, and
  length-quantile result tables
- leakage, human-record, and neighborhood audits under `docs/`

## Quick numerical reproduction

From the archive root:

```bash
python3 scripts/reproduce_paper_results.py
```

The script exits with a nonzero status if the packaged files do not match the
final 4,200-row, 14-condition submission scope or the paper-facing rounded
values.

To rerun only the neighborhood audit:

```bash
python3 scripts/verify_hrcgs_neighborhood_stats.py \
  --calibration_csv results/human_null_calibration_10000.csv.gz \
  --evaluation_csv results/hrcg_all_scores.csv.gz
```

## Full text-to-score reproduction

Full scoring additionally requires the raw Reddit/XSum files and frozen
UMBC 2-, 3-, and 4-gram KenLM binaries. These models are maintained separately on Hugging Face. Use explicit final-scope arguments:

```bash
python3 scripts/hrcg_final_main.py \
  --raw_dir /path/to/final_raw_data \
  --out_dir /path/to/output \
  --datasets reddit xsum \
  --generators claude-3-haiku deepseek-v3 gemini-2.5-pro \
               gpt-3.5-turbo gpt-4 gpt-4-turbo qwen3-235b-a22b \
  --kenlm_2 /path/to/umbc_2gram.binary \
  --kenlm_3 /path/to/umbc_3gram.binary \
  --kenlm_4 /path/to/umbc_4gram.binary \
  --calibration_csv results/human_null_calibration_10000.csv.gz \
  --rel_length_window 0.25 \
  --min_neighbors 100
```

## Excluded

Large neural-model weights, locally stored KenLM binaries, ARPA files, full raw
benchmark corpora, the complete UMBC corpus, and third-party baseline
repositories are not redistributed. Exact baseline configurations are reported
in the supplementary manuscript. This archive reproduces the proposed
HRCG/HRCG-S metrics and analyses; it does not redistribute third-party baseline
implementations or their model weights.

## Publication

**Training-Free Detection of LLM-Generated Text via
Human-Reference Cross-Order Gain**

AAAI 2027.

## Model repository

https://huggingface.co/usman514/HRCG-UMBC-KenLM

The frozen KenLM models are maintained separately from
this source-code repository.

See `models/model_manifest.json` for verified filenames,
SHA-256 checksums, revisions and current availability.

The model release is currently under preparation.

## Independent numerical reproduction

Install the tested numerical dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-numerical.txt

Run:

    python scripts/verify_saved_scores.py

The verifier independently recomputes 490 metric values
across seven scoring methods and 14 evaluation conditions
using the original 4,200 continuous score records.

No KenLM binaries or GPU inference are required for
this numerical verification.

## Evaluation protocol

- AUROC: scikit-learn ROC AUC.
- AUPRC: scikit-learn average precision.
- Thresholds: linear human-score quantiles at 0.99,
  0.95 and 0.90 within each evaluation condition.
- Decision rule: score greater than or equal to threshold.
- Score orientation: higher scores indicate AI evidence.
- Aggregation: macro-average across evaluation conditions.

For the seven audited scoring methods, the nominal FPR
levels of 1%, 5% and 10% correspond to achieved empirical
FPRs of 1.333%, 5.333% and 10.000%, respectively.

These condition-specific operating points are not
independently calibrated deployment guarantees.

## Reproducibility scope

The numerical verifier covers the proposed detector,
scoring-component analysis and order-pair analysis.

Fresh text scoring requires the original benchmark
inputs and frozen KenLM binaries. Third-party baseline
reproduction requires the corresponding implementations,
inputs and model configurations.

Additional rebuttal evidence and model artifacts are
being prepared for the complete release.
