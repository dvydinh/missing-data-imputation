# Missing-data imputation with conditional diffusion

**Specialized Project · Faculty of Computer Science and Engineering · HCMUT**

When a segment of an ECG is missing, several waveforms may agree with the signals on either side. This project uses diffusion to generate multiple plausible completions and asks two questions. How accurately do they reconstruct the hidden measurements? Does their spread reflect how uncertain those measurements are?

[Project brief](report/chuong/01-bai-toan.tex) · [Report in Vietnamese](report/README.md) · [Results by requirement](docs/results.md) · [Notebook index](notebooks/README.md) · [Reproduction guide](docs/reproduction.md)

## How imputation works

1. **Learn from complete records.** We standardize each channel using training statistics and train an unconditional diffusion model to denoise complete multivariate time series.
2. **Condition on observations.** We hide known measurements and retain their original values for scoring. The selected sampler, `prior_guidance`, uses the gradient of the reconstruction error at observed positions to guide denoising. The completed signal preserves the observed values.
3. **Generate 39 completions per record.** Different noise draws produce alternative values for the same missing entries. The sample mean is the point estimate for mean squared error (MSE), and the sample median is the estimate for mean absolute error (MAE).
4. **Evaluate uncertainty.** Fair CRPS scores the predictive distribution at each missing entry. The fair energy score assesses the missing values jointly. We compare the observed coverage and width of 50%, 80% and 90% prediction intervals.

The [method](report/chuong/02-phuong-phap.tex) describes the training objective and alternative samplers. The [evaluation design](report/chuong/03-thiet-ke.tex) defines the metrics and how we split the data.

## Data and missingness

| Data | Record | What it tests |
| --- | --- | --- |
| [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | 12 ECG leads × 1,000 time points at 100 Hz | Recovery of waveforms across leads. Patients stay in one split. |
| [UCI Gas](https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures) | 16 sensors × 256 time points at 100 Hz | Recovery of short sensor traces. Each recording is split chronologically. |
| [Simulated data](src/diffusion_imputation/models/oracle.py) | Gaussian, two-component Gaussian mixture and Student-t processes | Comparison with known conditional distributions under different distributional assumptions. |

In the main benchmark, masking is independent of signal values. **Entry** removes individual values at random. **Block** removes a contiguous interval with a separate start for each channel. **Blackout** removes the same interval across all channels. Methods see the same records and masks within a comparison.

| Tier A evaluation | Missingness cases | Records per case | Training seeds |
| --- | --- | ---: | --- |
| Measured grid | All three patterns at 10%, 30%, 50%, 70% and 90% | 256 | 17 |
| Measured core | Entry 50%, block 10%, 50% and 90%, blackout 50% | 512 | 17, 29, 43 |
| Simulations | All three patterns at 10%, 50% and 90% | 512 | 17, 29, 43 |

The measured core compares diffusion with mean imputation, KNN, linear interpolation, cross-channel regression, a neural regressor, an autoencoder, a variational autoencoder and CSDI. The five-rate grid omits CSDI. Simulations add an exact conditional reference.

## Main results

**Diffusion had the lowest mean fair CRPS in all five PTB-XL core cases and four of five UCI Gas cases.** Linear interpolation scored best on Gas when each channel lost a 90% block. These rankings summarize averages across training seeds. The [paired comparisons](report/bang/doi-chieu-chinh.tex) describe the statistical evidence.

The following test results cover **one missing block per channel at 50%**. Errors use standardized measurements. Lower errors and scores are better. A well-calibrated 90% interval should cover about 90% of the hidden values.

| Dataset | Method | MSE | MAE | Fair CRPS | 90% coverage |
| --- | --- | ---: | ---: | ---: | ---: |
| PTB-XL | Diffusion | 0.215707 | 0.172175 | 0.127931 | 88.97% |
| PTB-XL | Linear interpolation | 1.504892 | 0.674330 | 0.674330 | N/A |
| UCI Gas | Diffusion | 0.000218 | 0.006673 | 0.005149 | 62.66% |
| UCI Gas | Linear interpolation | 0.000111 | 0.007768 | 0.007768 | N/A |

Linear interpolation returns a point estimate, so its CRPS equals its MAE. On Gas, diffusion reduced MAE and CRPS while increasing MSE. The 90% intervals missed more than a third of the hidden values. A [separate classifier](docs/results.md#reading-the-classifier-auc) could distinguish freely generated signals from real signals on both datasets. The model still struggles to reproduce the full distribution of complete signals.

[Point errors](report/bang/sai-so-chinh.tex) · [PTB-XL scores](report/bang/chinh-ptbxl.tex) · [Gas scores](report/bang/chinh-gas.tex) · [Coverage and width](report/bang/phu-chinh.tex) · [1,320 aggregate scores](evidence/tier_a_crps.json)

## What belongs to the course project?

| Study | Scope and output |
| --- | --- |
| [Tier A](notebooks/01_tier_a) | The main test benchmark ends at **26A**. It verifies scores from A01-A10 and exports tables and figures. |
| [27A through 27E-R2](notebooks/02_validation) | Additional validation checks examine interval coverage, signal realism and the reverse sampling schedule. |
| [28A through 28Z](notebooks/03_gas_schedule) | A five-seed Gas validation study examines training and sampling at lower noise levels. The [fine schedule](evidence/gas_validation.json) improved mean CRPS by 4.62% relative to the original and increased MSE by 5.06%. Nominal 90% coverage rose from 63.30% to 77.03%. |

The follow-up studies leave the Tier A test results unchanged. Earlier pilot experiments used parts of the same test partitions. The exact overlap of records remains unresolved. See [limitations and evidence](docs/results.md) and the [run manifest](evidence/sources.json).

**Graduation project direction.** When the probability of missingness depends on hidden values (MNAR), the observed signal alone may support several explanations. Future work will study how event-probability bounds change across plausible missingness mechanisms. Preliminary sensitivity checks are exploratory. The current evidence does not support interpreting individual MNAR event probabilities. See the [research outlook](report/chuong/07-ket-luan.tex).

## Run or inspect the project

- **Inspect the results locally.** Start with the [results guide](docs/results.md) and [aggregate evidence](evidence). No GPU or Drive account is needed for these files.
- **Run the experiments on Colab.** Read the [input requirements](docs/validation.md#input-and-isolation) and [run order](docs/reproduction.md) before opening the [notebooks](notebooks/README.md). Prepared arrays, checkpoints and approval records live in the study's Drive workspace. Some replays require the original run IDs. A fresh clone alone cannot reproduce those runs.

### Which Python files run?

| Location | Role |
| --- | --- |
| [Python package](src/diffusion_imputation) | Implements the [model](src/diffusion_imputation/models/diffusion.py), [training](src/diffusion_imputation/training/updates.py), [masks](src/diffusion_imputation/data/masks.py) and [metrics](src/diffusion_imputation/evaluation/metrics.py). The initial launchers 1001, 1101 and 1102 verify and use a repository revision. |
| [Study workers](notebooks/workers) | Readable copies of the [study code](notebooks/workers/study.py), dataset-specific workers and [A01-A10 scheduler](notebooks/workers/tier_a.py). Colab executes the versions packaged inside the notebooks. Editing these copies leaves the notebooks unchanged. |
| [CSDI adapter](src/diffusion_imputation/legacy/query_comparator.py) | The current study still imports the CSDI loader, side information and loss from this earlier module. |
| [Scripts](scripts) and [tests](tests/colab) | Generate the initial launchers, compare embedded code with the repository and check numerical behavior and work allocation. |

See the [execution map](notebooks/README.md#which-code-runs-in-colab) for the notebook-specific details.

### Local checks

Run these commands from the repository root with Python 3.11 or 3.12. They check the source and recorded results without starting a training job.

```bash
python -m pip install -e '.[dev,stage1]'
python scripts/static_validate.py
python scripts/check_release.py
python -m pytest -q
ruff check .
ruff format --check .
python -m build
```
