# Colab notebooks

The course benchmark ends at **26A**. The 27 and 28 series are follow-up validation experiments. For the archived results, see the [score tables and limitations](../docs/results.md).

**Before running** check the [Drive inputs and run order](../docs/reproduction.md). Notebook 21 needs the approved decision from [20](prerequisites/06_protocol/20_Review_and_authorize_protocol_CPU.ipynb). A fresh Drive account also needs the prepared data, matching checkpoints and study records described in the guide. The [prerequisites](prerequisites) are grouped separately so a completed run can reuse its own verified inputs.

## Tier A

1. [21 - Freeze evaluation inputs](01_tier_a/21_Freeze_evaluation_inputs_CPU.ipynb) prepares the approved evaluation. Reuse its result if complete.
2. Run the independent workers and both preparation jobs below. Each worker should have a single active session. Let the completed preparation job synchronize before starting its dependent worker.
3. [22G - Verify the five rates](01_tier_a/22G_Verify_five_rates_CPU.ipynb) is an optional inspection of the measured grid.
4. [26A - Verify and export](01_tier_a/26A_Export_CPU.ipynb) checks all 1,320 scores and the required auxiliary tasks after the ten workers finish.

| Required input | Workers | Work |
| --- | --- | --- |
| 21 | [A01](01_tier_a/A01_G4.ipynb), [A02](01_tier_a/A02_G4.ipynb), [A03](01_tier_a/A03_G4.ipynb), [A04](01_tier_a/A04_G4.ipynb) | Measured grid, core cases and seed 17 simulations |
| 21 | [A06](01_tier_a/A06_G4.ipynb), [A07](01_tier_a/A07_G4.ipynb), [A08](01_tier_a/A08_G4.ipynb), [A09](01_tier_a/A09_G4.ipynb) | Core cases and additional simulation seeds |
| 21 then [23A - Gaussian reference](01_tier_a/23A_Gaussian_oracle_and_bank_G4.ipynb) | [A05](01_tier_a/A05_G4.ipynb) | Core cases, simulations and 24C-F |
| 21 then [23B - ECG reference](01_tier_a/23B_ECG_bank_s17_G4.ipynb) | [A10](01_tier_a/A10_G4.ipynb) | Core cases, simulations and the approved ECG tasks 24A and 25A |

The archived protocol enabled the ECG sensitivity calculations. They do not establish the validity of individual MNAR predictions. The course benchmark uses three core training seeds, with one seed for the five-rate grid.

## 27 - Validation diagnostics

| Notebook | Purpose | Inputs |
| --- | --- | --- |
| [27A](02_validation/27A_Gas_validation_G4.ipynb) | Gas interval scaling between two validation periods | Approved model and validation windows |
| [27B](02_validation/27B_Prior_and_sampler_diagnostics_CPU.ipynb) | Compare unconditional and reconstructed signals on both datasets | Saved validation diagnostics |
| [27C](02_validation/27C_Gas_reverse_grid_G4.ipynb) | Compare three reverse sampling grids | Frozen Gas model |
| [27D](02_validation/27D_Gas_equal_budget_G4.ipynb) | Compare two 50-step grids and a 53-step reference | 27A and 27C |
| [27E-R2](02_validation/27E-R2_Gas_replication_G4.ipynb) | Replicate the sampling and interval comparisons for seeds 29 and 43 | 27A, 27C and 27D |

## 28 - Gas prior training and validation

Start the training notebook first in each pair. Launch its partner in a separate session near the update shown below. The training session waits for its partner and merges the results. Pairs for different seeds can run concurrently.

| Seed | Training and merge | Start partner near update | Partner |
| ---: | --- | ---: | --- |
| 17 | [28A1](03_gas_schedule/GPU01_28A1_s17_Train_G4.ipynb) | 25,000 | [28A2](03_gas_schedule/GPU06_28A2_s17_Validation_G4.ipynb) |
| 29 | [28B1](03_gas_schedule/GPU02_28B1_s29_Train_G4.ipynb) | 13,000 | [28B2](03_gas_schedule/GPU07_28B2_s29_Validation_G4.ipynb) |
| 43 | [28C1](03_gas_schedule/GPU03_28C1_s43_Train_G4.ipynb) | 31,000 | [28C2](03_gas_schedule/GPU08_28C2_s43_Validation_G4.ipynb) |
| 53 | [28D1](03_gas_schedule/GPU04_28D1_s53_Train_G4.ipynb) | 25,000 | [28D2](03_gas_schedule/GPU09_28D2_s53_Validation_G4.ipynb) |
| 67 | [28E1](03_gas_schedule/GPU05_28E1_s67_Train_G4.ipynb) | 25,000 | [28E2](03_gas_schedule/GPU10_28E2_s67_Validation_G4.ipynb) |

[28Z - Five-seed summary](03_gas_schedule/28Z_Gas_five_seeds_CPU.ipynb) reads the five combined summaries. The [validation evidence](../evidence/gas_validation.json) is separate from the [Tier A test scores](../evidence/tier_a_crps.json).

## Which code runs in Colab?

| Notebooks | Source used at runtime |
| --- | --- |
| [1001, 1101 and 1102](prerequisites/01_initial_checks) | The repository launchers fetch the selected revision and check the package, configuration, generator tests and project metadata. The standalone versions bundle the same inputs. |
| 21, 22G, 23A and 23B | Each notebook unpacks its archived Python package and runs the embedded [study driver](workers/study.py) for the selected action. |
| A01-A10 and 26A | A01-A10 run the same embedded [scheduler](workers/tier_a.py) with different worker IDs. 26A uses a separate export script. |
| 27A, 27C, 27D, 27E-R2 and the 28 training and evaluation pairs | Each notebook unpacks the study code and runs its own embedded Python worker. |
| 27B and 28Z | These analyses read saved results directly from Drive using Python in the notebook cells. |

### Inspecting and changing the source

The [Gas worker](workers/gas_wp1.py), [PTB-XL worker](workers/ptb_wp1.py), study driver and scheduler are readable copies of the archived code. The [release checker](../scripts/check_release.py) verifies their contents against the notebooks and checks the [notebook digests](manifest.json). Editing a copy or the local Python package does not update the code packed into an existing notebook.

From the repository root, use `python scripts/check_release.py --extract` to inspect notebook-specific scripts in `deliverables/source/`. This command runs no Colab cells.

Use `python scripts/build_generator_notebooks.py` to regenerate **only 1001, 1101 and 1102** and their standalone copies. The builder does not regenerate the later study notebooks. Keep any modified experiment separate from the archived release so the [recorded results](../evidence/sources.json) remain traceable to the code that produced them.
