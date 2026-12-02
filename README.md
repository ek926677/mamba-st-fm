# Mamba-Driven Spatio-Temporal Foundation Model for Cross-Subject Motor Imagery EEG Pattern Recognition in Closed-Loop Brain-Computer Interfaces

This project prepares EEG recordings, trains a subject-conditioned selective-state model and evaluates held-out subjects. The current bidirectional scan is an engineering approximation of the manuscript's Mamba-2 architecture; the reported benchmark results have not been reproduced.

## Setup

Install the packages in `code/requirements.txt`, then run the commands below from the `code` directory. Dataset locations and access terms are listed in `dataset_urls.txt`. No datasets are bundled.

```sh
python -m pip install -r requirements.txt
```

## Data preparation

Prepare one archive per dataset. Include recordings for at least two subjects, keeping original filenames and consistent channels and sampling rates.

| Dataset | Input | Support |
| --- | --- | --- |
| BCI Competition IV-2a | BNCI MATLAB files | Real-file conversion checked |
| BCI Competition IV-2b | BNCI MATLAB files | Real-file conversion checked |
| PhysioNet EEGMMIDB | EDF recordings | Real-file conversion and training checked |
| OpenBMI | MOABB subject IDs | Adapter included; original files not checked |
| High-Gamma | MOABB subject IDs | Adapter included; original files not checked |
| SHU | Processed task windows | Requires a source with pre-cue baseline and a validated reader |

```sh
python prepare.py iv2a --files A01T.mat A02T.mat --output iv2a.npz --settings iv2a.json
python prepare.py iv2b --files B01T.mat B02T.mat --output iv2b.npz --settings iv2b.json
python prepare.py physionet --files S001R04.edf S002R04.edf --classes 2 --output physionet.npz --settings physionet.json
python prepare.py openbmi --subjects 1 2 --output openbmi.npz --settings openbmi.json
python prepare.py highgamma --subjects 1 2 --output highgamma.npz --settings highgamma.json
```

MOABB may download recordings during preparation. PhysioNet two-class analysis accepts imagery runs 04, 08 and 12; four-class analysis also accepts 06, 10 and 14. High-Gamma records executed movements. The SHU processed release does not provide the pre-cue baseline needed by the subject descriptor.

Preparation extracts four seconds after the cue and one second of preceding baseline. It applies a 4–40 Hz bandpass and 50 Hz notch. Filter details, baseline duration, artifact handling, normalization and channel grouping are engineering defaults where the manuscript does not specify them. Review the resulting settings and montage before training.

## Training and evaluation

Choose the held-out subject from the prepared archive. Run pretraining and fine-tuning separately for each held-out subject:

```sh
python experiment.py iv2a.json iv2a.npz iv2a-01 pretrain.pt --stage pretrain
python experiment.py iv2a.json iv2a.npz iv2a-01 finetune.pt --stage finetune --initial-state pretrain.pt
```

The evaluation metrics are written alongside the fine-tuned model state. Verify subject identities across sources before combining cohorts. The manuscript's OpenBMI eight-fold assignment is unavailable. The reported chance-adjusted accuracy follows the manuscript's stated formula and is not general Cohen kappa for unequal class marginals.

## Verification and limitations

The documented checks and unresolved claims are in `verification_report.json` and `claim_to_code.json`. Limited source-data conversion and training have been run; they do not establish clinical performance or reproduce the manuscript's tables. The envelope mask rate is sampled in expectation, and band-specific input masking is approximate.
