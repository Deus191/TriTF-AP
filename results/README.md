# OpenBMI subject-wise results

`subject_results.csv` is copied from the local TriTF-LOSO working directory
(`TriTF_LOSO_20261215/results/subject_results.csv`, frozen 2026-12-15).
It is a per-subject table for the **OpenBMI LOSO** protocol (all sessions of
the held-out subject form the test set), with models M1-M4 at seed 42.
The first 56 rows are BCI IV-2b LOSO; the OpenBMI rows follow them.

Columns: `Dataset,Subject,Model,Seed,ACC,Kappa`.
`ACC` is in percent; `Kappa` is the original (unnormalized) value.

OpenBMI **HO** (session 1 for train/validation, session 2 for test) per-subject
accuracy was not available on the local machine at the time of upload and is
therefore not included here. Do not derive individual HO values from means.
