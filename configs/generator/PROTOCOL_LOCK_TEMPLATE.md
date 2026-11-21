# Protocol lock draft (unsigned)

Fill in every field and commit this file before any notebook reads the test fold. Anything decided after this commit is labelled exploratory in the report.

- Date and time (UTC):
- Signed by:
- Repository commit:
- Validation study identifier: generator-validation-v1
- Final study identifier:
- Previously viewed pilot records and patient or time-block overlap:
- Independent held-out subset or explicit exploratory designation:

## Generator (WP1)

| Rung | Kept? | Val fair CRPS entry-50 | block-50 | blackout-50 | Paired SE |
| --- | --- | --- | --- | --- | --- |
| R0 committed configuration | | | | | |
| R1 budget in updates, schedule, weight averaging | | | | | |
| R2 masks sampled per batch | | | | | |
| R3 single-precision sampling | | | | | |
| R4 anchored residual | | | | | |

- Final configuration file and its hash:
- Number of updates, batch size, measured throughput:
- Gate G1, PTB-XL (pass / fail on entry only / fail):
- Gate G1, Gas:

## Sampler (WP3)

| Candidate | Fidelity bar met | Coherence AUC (3 masks) | Max abs. SMD | Variance ratio range | Val fair CRPS | Network evaluations per record |
| --- | --- | --- | --- | --- | --- | --- |
| Amortised | | | | | | |
| Replacement | | | | | | |
| RePaint | | | | | | |

- Sampler for the benchmark:
- Sampler for the MNAR study (or "none eligible", with the measured incoherence):

## Evaluation (WP4, WP5)

- Hash of the per-record evaluation masks:
- Hash of the test subsets (256 for the grid, 512 for the core cases):
- Cases: 30 grid cases at seed 17; core cases entry-50, block-10, block-50, block-90, blackout-50
- Methods:
- Training seeds:
- Draws per record (K) and interval order statistics:
- Contrasts: diffusion vs best classical; diffusion vs same-backbone regressor; diffusion vs CSDI
- CSDI budget rule and wall-clock cap:

## Mechanism study (WP6)

- Query mask (window index, start and end sample):
- Primary query: leads, statistic, thresholds c1 and c2 (from validation):
- Cell edges of the query-aware partition:
- Visible features and their cut points:
- Values of the sensitivity parameter:
- Prior audit: KS distance per statistic, difference in event frequency, verdict (interpretable / not interpretable):

## Bars and readings

Copied unchanged from Sections 3 and 5 of the plan. Note here any bar that was changed before this commit, and why:
