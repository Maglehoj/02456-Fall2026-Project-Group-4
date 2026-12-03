# Part 4 – Molecular Foundation Models

## ChemBERTa

Pretrained model: DeepChem/ChemBERTa-77M-MTR.

Two encoder-training strategies were evaluated:
- Fine-tuned: pretrained encoder and prediction head trained together.
- Frozen: pretrained encoder fixed, prediction head trained.

Four experiments were conducted: fine-tuned regression, frozen regression,
fine-tuned classification and frozen classification. Each experiment used
three seeds.

### Validation results (mean ± standard deviation)

| Task | Configuration | Metric |
|---|---|---:|
| Regression | Fine-tuned | 0.7489 ± 0.0023 |
| Regression | Frozen | 0.7662 ± 0.0059 |
| Classification | Fine-tuned | 0.2531 ± 0.0315 |
| Classification | Frozen | 0.2843 ± 0.0046 |

### Test results (mean ± standard deviation)

| Task | Configuration | Metric |
|---|---|---:|
| Regression | Fine-tuned | 0.7998 ± 0.0059 |
| Regression | Frozen | 0.8144 ± 0.0125 |
| Classification | Fine-tuned | 0.1158 ± 0.0384 |
| Classification | Frozen | 0.1114 ± 0.0237 |

Lower MA-ST-RAE indicates better regression performance; higher MCC
indicates better classification performance.

### Findings

- Fine-tuning performed better than freezing for regression.
- Freezing performed better on validation for classification.
- Neither ChemBERTa configuration outperformed the molecular-feature
  baseline on validation.
- Both classification configurations showed a substantial validation-to-test
  performance drop.
- The results indicate that encoder fine-tuning strategy has task-dependent
  effects.

## MoLFormer XL

MoLFormer XL results below were reported by a teammate and are not generated
by the ChemBERTa experiments.

Reported validation results (mean over three seeds):
- Regression MA-ST-RAE: 0.7457
- Classification MCC: 0.2754

Test metrics were not available when this document was prepared.

## Comparison and limitations

Atom-JEPA currently has the strongest reported validation results among
the compared models. ChemBERTa and MoLFormer did not outperform the
molecular-feature baseline on the reported validation metrics.

The baseline and Atom-JEPA results currently available are single selected
runs, whereas ChemBERTa and MoLFormer validation results are reported over
three seeds. Comparisons should acknowledge this difference.

Test metrics must be used only for final evaluation, not model selection.
