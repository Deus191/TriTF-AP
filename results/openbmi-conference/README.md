# OpenBMI conference results and historical records

These files preserve subject-level accuracy records recovered from the TriTF-AP conference experiment archives. Accuracy is stored as a fraction using the decimal precision in each source. Subject identifiers use OpenBMI IDs 1 through 54.

- **MASSANet** has 54 records per protocol with explicit labels in the seed-42 summaries. The archived configuration gives session 1 for training and validation and session 2 for testing in HO, and both labeled sessions of the held-out subject for testing in LOSO. The respective means and sample standard deviations are 60.72% ± 16.45% and 65.28% ± 11.97%.
- **Deep ConvNet and EEG-Inception** have historical LOSO vectors with mean and sample standard deviation matching the paper to two decimal places. The original test split and checkpoint selection remain unverified.
- **EEGNet and DMSACNN** have historical LOSO candidates whose statistics differ from the paper. EEGNet includes mean and last-epoch validation accuracy. The CSV records the original metric for each candidate.
- **TriTF-AP LOSO** comes from the VAE archive and agrees with the 54 subject values in the historical significance-test input. Its mean is 71.574074% and its sample standard deviation is 13.090183%, compared with 12.89% in the paper. The source metric is maximum logged validation accuracy. The original split manifest is unavailable.
- **TriTF-AP HO candidate** has a mean of 70.046296% and a sample standard deviation of 13.331856%, both matching the paper at displayed precision. Its source was filed under LOSO, and the session 1 to session 2 assignment is unverified. The source metric is maximum logged validation accuracy.

## Files

| File | Contents |
| --- | --- |
| [Baseline coverage](OpenBMI_baseline_coverage.csv) | All 12 combinations in the paper, including missing vectors and comparisons with the reported statistics |
| [Baseline subject accuracy](OpenBMI_baseline_subject_accuracy.csv) | 54 observations per archived vector, with metric, provenance status, source path, and source file hash |
| [TriTF-AP LOSO subject accuracy](OpenBMI_LOSO_subject_accuracy.csv) | The historical 54-subject VAE vector and its source logs |
| [TriTF-AP HO candidate](OpenBMI_HO_subject_accuracy_candidate.csv) | The 54-subject vector with unverified session assignments |

The coverage table identifies archived final test results, entries that match the reported summary statistics with incomplete provenance, historical alternatives with different statistics, and combinations for which a subject-level vector was not found. The full set of six paired baseline comparisons from the paper could not be recovered from this archive.

Source paths use relative identifiers for the local archives. The prefix **icassp2027.rar!/** identifies members of the conference backup. **historical-materials/statistics/** identifies the prior significance-testing directory. **historical-1DCNNMI/zylog/openbmi/** identifies the original experiment log archive. The earlier December rerun remains documented in [the parent results directory](../README.md).
