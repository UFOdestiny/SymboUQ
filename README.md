# SymboUQ

**SymboUQ: Symbolic Uncertainty Quantification for Spatial Reasoning in LLMs** · AAAI-27

Dahai Yu, Lin Jiang, Rongchao Xu, and Guang Wang · Florida State University

[Paper on arXiv](https://arxiv.org/abs/2608.00417) · [Citation](#citation)

SymboUQ estimates the probability that a frozen language model's final answer to a spatial reasoning question is correct. It combines evidence from the generated trace, the model's representations, and its decoding scores.

![SymboUQ framework with a worked spatial example](assets/framework.png)

The **Layout Auditor** checks the generated claims against the scene and the preceding reasoning. The **Determinacy Profile** records the share of claims parsed and the share of parsed claims that receive a definite verdict. **DARC** uses these fractions to modulate candidate scores and fits a reliability estimate on labeled target-validation traces.

## Contents

This release includes the auditor, frozen-model feature extraction, five dataset adapters, the individual scorers used by DARC, and the training and evaluation pipeline. Independent comparisons, analysis and plotting scripts, checkpoints, predictions, evaluation tables, and manuscript sources are outside the release. The original retained trace lists are unavailable. The pipeline supports fresh experiments. Exact numerical reproduction of the historical tables requires artifacts beyond this release.

## Installation

The auditor example below uses the Python standard library. For the full pipeline, install the dependencies in a CUDA environment with PyTorch and vLLM compatible with your GPU. The smoke run used Python 3.11, vLLM 0.19.1 and an NVIDIA B200.

```bash
python -m pip install -r requirements.txt vllm
```

## Configuration

The pipeline uses ordinary directories under `./symbouq` for models, datasets, caches, logs and results. Copy `.env.example` to `.env` to override these locations. `MODELS_ROOT` contains one directory per model. `DATASETS_ROOT` contains the prepared datasets. Set `SKIP_DOWNLOAD=1` to reuse them. Gated model downloads require Hugging Face access and an `HF_TOKEN`. Supply the same variables in the shell when invoking the Python scripts directly. Use a fresh runtime root for a new run, especially after changing a sample limit.

## Data and models

| Dataset | Role and source |
| --- | --- |
| StepGame | Source training and in-domain evaluation. [StepGame](https://huggingface.co/datasets/ZhengyanShi/StepGame) |
| SpaRTQA | Multiple-choice transfer. [SpaRTQA](https://huggingface.co/datasets/tasksource/spartqa-mchoice) |
| SpaRTUN | Transfer with set-valued answers. [SpaRTUN](https://huggingface.co/datasets/tasksource/SpaRTUN) |
| SpaceNLI | Transfer using a stratified 80/10/10 split of the upstream train pool. [SpaceNLI](https://huggingface.co/datasets/tasksource/SpaceNLI) |
| SpaRP | Transfer using the PS3 StepGame-Ext-01 subset. [SpaRP](https://huggingface.co/datasets/UKPLab/sparp) |

| Model | Role | Run key |
| --- | --- | --- |
| Mistral-7B-Instruct-v0.3 | Frozen backbone, main comparison | `mistral` |
| Llama-3.1-8B-Instruct | Frozen backbone | `llama` |
| Gemma-2-9b-it | Frozen backbone | `gemma` |
| Qwen3-8B | Frozen backbone | `qwen` |
| Qwen3-1.7B | Local judge for intermediate claims | All four runs |

## Running the pipeline

From the repository root, try the Layout Auditor on two claims about the same scene.

```python
from spatial_constraints import analyze_trace

audit = analyze_trace(
    "A is north of B. B is east of C.",
    "Where is A relative to C?",
    [
        {"text": "A is north-east of C", "claim_type_id": 1},
        {"text": "A is north-west of C", "claim_type_id": 2},
    ],
)
print([claim.status for claim in audit.claims])
# ['entailed', 'contradicted']
```

Run one backbone, for example Mistral.

```bash
bash jobs/run_backbone.sh mistral
```

Use `llama`, `gemma`, or `qwen` to select another backbone. On Slurm, submit from the repository root with `sbatch jobs/run_backbone.sh mistral`. The pipeline downloads its inputs, generates and audits traces, labels claims locally, trains the base scorers on StepGame, and evaluates them on the in-domain and transfer splits. DARC selects its design and regularization on target validation and fits a monotone calibrator using ordinary validation Brier loss. Test reports include AUROC and class-balanced Brier loss.

The data preparation stage uses pinned upstream snapshots. To prepare StepGame offline and compare every split, row, and field with a saved Hugging Face dataset, run

```bash
python scripts/prepare.py dataset --repo_id ZhengyanShi/StepGame --local_name StepGame \
    --source_dir /path/to/upstream/files --verify_against /path/to/reference/hf_dataset
```

The default limits are 5,000 training, 2,000 validation and 3,000 test examples on StepGame and 2,000 validation and 3,000 test examples per transfer target, subject to split size and trace retention. Sampling during data preparation uses seed 2026. Each run writes `results/constraint_guided_<run key>/DARC/<dataset>/evaluation_report.json` under the runtime root. Each report contains per-trace predictions, retained signals, the selected feature design and the calibration choice. StepGame uses the output key `id`.

**Feature extraction caveat.** In the batched vLLM feature pass, unequal prompt lengths can shift the gathered features for shorter, left-padded examples. The stored token likelihoods in that path also use logits from the same sequence position. These details matter when comparing fresh decoding scores with archived scores. A generation batch size of one avoids the padding issue.

## DARC feature designs

| Design key | Inputs |
| --- | --- |
| `h_score` | Screened base scores |
| `h_sym` | Base scores and their products with the parsed-claim fraction π |
| `h_det` | The preceding blocks and base scores multiplied by δ, the fraction of all claims receiving a definite verdict |

## Repository layout

| Path | Contents |
| --- | --- |
| `spatial_constraints/` | Scene parser, relation solver and Layout Auditor |
| `data/`, `engine/` | Dataset adapters, feature cache and frozen-model inference |
| `models/` | Trace aggregation, calibration and candidate score implementations |
| `jobs/` | Backbone launcher and pipeline stages |
| `scripts/`, `utils/` | Generation, claim labeling, evaluation, DARC and data preparation |

## License

The code is distributed under the [MIT License](LICENSE). Model weights and datasets are distributed by their respective providers.

## Citation

If you use SymboUQ in your research, please cite our paper.

```bibtex
@inproceedings{yu2027symbouq,
  author    = {Yu, Dahai and Jiang, Lin and Xu, Rongchao and Wang, Guang},
  title     = {{SymboUQ}: Symbolic Uncertainty Quantification for Spatial Reasoning in {LLMs}},
  booktitle = {Proceedings of the Forty-First AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2608.00417}
}
```
