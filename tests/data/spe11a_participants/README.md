# SPE11-A: sparse time series of the 21 published submissions

**What this is.** The `spe11a_time_series.csv` of each of the 21 SPE11-A submissions
to the 11th SPE Comparative Solution Project: 13 columns (`t`, `p1`, `p2`, the mass of
CO2 in boxes A and B split into mobile / immobile / dissolved / sealed, `mC`,
`sealTot`), from t = 0 to 4.32e5 s (120 h). `<group>.csv` is group `<group>`'s file.

**Source.** Flemisch, B., Nordbotten, J. M., Fernø, M., Lie, K.-A., Kovscek, A., Both, J.,
Møyner, O., Sandve, T. H., et al. (43 authors; the full list is in the dataset record):
*The 11th SPE Comparative Solution Project: Submitted Data*, DaRUS, 2025, version 1.0,
[doi:10.18419/DARUS-4750](https://doi.org/10.18419/DARUS-4750).

**Licence.** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit as above.
No endorsement by the authors or their institutions is implied.

**Changes made.** Each file was extracted unmodified from its group's archive
(`spe11a/<group>/spe11a_time_series.csv` inside `spe11a_<group>.zip`) and renamed to
`<group>.csv`. Only this one file of each archive is here (2.1 MB of a 28 GB dataset); the
dense maps and the SPE11-B and SPE11-C submissions are not. `SHA256SUMS` lists the
checksums of the files as stored here.

**What it is for.** `tests/test_spe11a_participants.py` checks runsim's SPE11-A against
these series. The problem definition is Nordbotten, J. M., Fernø, M. A., Flemisch, B.,
Kovscek, A. R. and Lie, K.-A., *The 11th Society of Petroleum Engineers Comparative
Solution Project: Problem Definition*, SPE J. 29 (2024) 2507-2524,
[doi:10.2118/218015-PA](https://doi.org/10.2118/218015-PA).
