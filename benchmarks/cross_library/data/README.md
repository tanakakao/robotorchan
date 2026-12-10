# Public benchmark data snapshot

`concrete.csv.gz` contains the original [UCI Concrete Compressive Strength CSV](https://archive.ics.uci.edu/static/public/165/data.csv),
compressed without changing its contents. The [dataset](https://doi.org/10.24432/C5PK67)
is attributed to I-Cheng Yeh and distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The SHA-256 of the uncompressed CSV is
`8d4b15b6fc68cd932d745cbd663d5ceae66dd54422e99c1e4865f2936ab7e2af`.
The compressed copy lets the [concrete case study](../../../examples/notebooks/case_studies/materials/concrete_strength_optimization.ipynb)
use the published dataset without a network connection.

## Material case study catalogs

The following compressed CSVs support the material notebooks without a network connection.
They preserve the candidate order and outcomes used in the published benchmark.

| Snapshot | Data and changes |
| --- | --- |
| `supercon-catalog.csv.gz` | 182 Y–Ba–Cu–O compositions. Filtered to four elements, converted to atomic fractions, and averaged critical temperatures for matching compositions. |
| `titanium-catalog.csv.gz` | 35 Ti-6Al-4V settings. Selected rows with both ultimate tensile strength and mean XCT surface roughness. Retained laser power, scan speed, and original Excel row number. |
| `descriptors-catalog.csv.gz` | 512 sets of 81 descriptors in their original units. Averaged measurements for identical descriptors and selected the published sample of candidates. |

The two superconductor catalogs are derived from Kam Hamidieh's
[Superconductivty Data](https://doi.org/10.24432/C53P47). The titanium catalog is derived from
[the Ti-6Al-4V dataset](https://doi.org/10.5281/zenodo.6587905) by Qixiang Luo, Yin Lu,
Timothy W. Simpson, and Allison M. Beese. The datasets are attributed to their creators under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[The catalog manifest](material-catalogs.json) records the source URL and file checksum, plus the
SHA-256 of each uncompressed CSV.

To rebuild the snapshots from the original data using the benchmark extraction code, use the
[published CPU environment](../README.md#reproduce-the-smoke-run) and run from the checkout root.

```sh
python -m pip install --no-deps --require-hashes -r benchmarks/cross_library/requirements-phase9-materials.lock
PYTHONPATH=src python -m benchmarks.cross_library.case_studies.export_material_case_data \
  --data-dir results/material-source-data --output results/material-catalogs
```

- [Material composition and process benchmark](../results/case_studies/materials/README.md)
- [Descriptor-based exploration benchmark](../results/case_studies/learning/README.md)

## Electronic materials case study catalogs

| Snapshot | Data and changes |
| --- | --- |
| `mp_dielectric-catalog.csv.gz` | 104 oxide structures with Materials Project IDs, atomic fractions, space groups, volumes per atom, calculated band gaps, energies above the hull, and reported static polycrystalline relative permittivities. |
| `p3ht_cnt-catalog.csv.gz` | 178 recipes from 233 published conductivity measurements. Arithmetic means in S/cm are grouped by the five published recipe percentages. Each group retains its replicate count and one-based CSV line numbers. |

The dielectric catalog combines the [Petousis et al. DFPT data](https://doi.org/10.5061/dryad.ph81h)
([Zenodo mirror, CC0](https://zenodo.org/records/4987552)) with the `2023-01-10-mp-energies.csv.gz`
file from [Matbench Discovery](https://doi.org/10.6084/m9.figshare.22715158) (CC BY 4.0, Materials
Project v2022.10.28). The oxide subset contains only O and one or two elements from the exporter’s
cation list. It has 118 rows before matching rows by Materials Project ID and fractional composition.
The band gap and permittivity come from the DFPT release, while the convex-hull distance comes from
the later energy table. Cite [Petousis et al.](https://doi.org/10.1038/sdata.2016.134),
[Matbench Discovery](https://doi.org/10.1038/s42256-025-01055-1), and
[Materials Project](https://doi.org/10.1063/1.4812323) when reusing the catalog.

The P3HT/CNT inputs and outcomes are from the [pinned PV-Lab CSV](https://github.com/PV-Lab/Benchmarking/blob/7585c517ad88e676c42c6bf24a8ad278e01ddb21/datasets/P3HT_dataset.csv).
The upstream README requests attribution to [Liang et al.](https://doi.org/10.1038/s41524-021-00656-9)
and [Bash et al.](https://doi.org/10.1002/adfm.202102606). It describes the work as BSD-2-Clause,
and the pinned repository contains an [MIT license file](PV-Lab-Benchmarking-LICENSE.txt).

To regenerate these two catalogs, save the three pinned source files linked in
[the manifest](material-catalogs.json) as `dielectric_tensors_and_refractive_indices_v3.json`,
`2023-01-10-mp-energies.csv.gz`, and `P3HT_dataset.csv`. The exporter checks their SHA-256 before
reading them. Install `pymatgen` for this regeneration step and run from the checkout root.

```sh
python -m pip install -e ".[dataframe]" pymatgen
python -m benchmarks.cross_library.case_studies.export_material_case_data \
    --electronic-materials --data-dir results/material-source-data --output results/material-catalogs
```

The [dielectric notebook](../../../examples/notebooks/case_studies/materials/materials_project_dielectric_screening.ipynb)
and [conductivity notebook](../../../examples/notebooks/case_studies/manufacturing/p3ht_cnt_conductivity_optimization.ipynb)
read the bundled catalogs without a network connection or a Materials Project API key.

## Concrete slump test measurements

`slump.csv.gz` preserves the original [Concrete Slump Test data file](https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/slump/slump_test.data).
The [dataset](https://doi.org/10.24432/C5FG7D) is attributed to I-Cheng Yeh under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The SHA-256 of the decompressed file is
`78cea9fbb28ad8fc17f389e216e724dc04642c6c363143e67f6bcb97e74525ee`.
The [manufacturing case studies](../../../examples/notebooks/case_studies/README.md#製造プロセス品質)
use the 103 measured recipes to study continuous constraints, pass/fail inspection,
and the slump process window.

## Engineering case study source data

These compressed files preserve the original UCI data used by the engineering
notebooks. Each uncompressed snapshot is checked with the SHA-256 declared in the
benchmark runner before it is parsed. The datasets are attributed to the creators
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Snapshot | Source | SHA-256 of uncompressed data |
| --- | --- | --- |
| `energy.csv.gz` | [Energy Efficiency](https://doi.org/10.24432/C51307), Athanasios Tsanas and Angeliki Xifara | `db44dbe453acd464b5cf65be2fb01a28aa9c5b2630300e65fbe28cde35f5d96f` |
| `airfoil.csv.gz` | [Airfoil Self-Noise](https://doi.org/10.24432/C5VW2C), Thomas Brooks, D. Pope, and Michael Marcolini | `0beffa51c5b1493960d046c7d512a67d06a7884df6db599408087ee2fc2fc18a` |
| `yacht.csv.gz` | [Yacht Hydrodynamics](https://doi.org/10.24432/C5XG7R), J. Gerritsma, R. Onnink, and A. Versluis | `00dfecc0fc01ddd4c90b558a3ac11b246df8ebcfea130724223475a9a67f0ea1` |

The yacht source is a whitespace-delimited table. It uses the same cache
filename convention as the other benchmark inputs.

## Classification and active learning source data

The original UCI archives below are included for offline execution and checked
against the same SHA-256 values as the published benchmarks. The included archive
files are unmodified. For Wine Quality, the notebook reads the red wine table.
The datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Snapshot | Source | SHA-256 |
| --- | --- | --- |
| `steel.zip` | [Steel Plates Faults](https://doi.org/10.24432/C5J88N), Massimo Buscema, Stefano Terzi, and William Tastle | `cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919` |
| `wine.zip` | [Wine Quality](https://doi.org/10.24432/C56S3T), Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos, and José Reis | `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4` |
| `rice.zip` | [Rice (Cammeo and Osmancik)](https://doi.org/10.24432/C5MW4Z), Ilkay Cinar and Murat Koklu | `fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9` |

## Corn near-infrared spectra

`corn-perten.csv.gz` contains the unchanged `Corn_sensAIfood_Perten.csv` member of
[sensAIfood (IG19145), *Cereal NIR data and reference protein and moisture (Perten set)*, Version 1](https://doi.org/10.5281/zenodo.15838136).
The dataset was curated by Dário Passos and the Perten data were contributed by Martin Lagerholm.
The source is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The source ZIP has MD5 `d7666419f0de9385b1fe1da517c2d478`. The SHA-256 of the uncompressed
CSV is `967428a8f062e6e90294101af44e3b74ce8a242f1c6a9149f2896f88fcaec0e9`.
The [band-selection case study](../../../examples/notebooks/case_studies/manufacturing/corn_nir_band_selection.ipynb)
and [regression active-learning case study](../../../examples/notebooks/case_studies/active_learning/corn_nir_moisture_active_learning.ipynb)
use the 141 spectral measurements and reference moisture from the same 150 samples.

## NIST Fe–Ga–Pd X-ray diffraction window

`fegapd-xrd-window.csv.gz` contains 278 composition rows and the corresponding measured
intensities in the 43.80–45.60° 2θ window, sampled every 0.02°. The National Institute of
Standards and Technology provides the source data in [CAMEO 1.0](https://doi.org/10.18434/mds2-2480)
under the [NIST data terms](https://www.nist.gov/open/license). On 2026-12-08 we combined
`FeGaPd_CMP.txt` and `FeGaPd_XRD.txt` by their original row order, added a one-based sample ID,
retained the angle window, and converted the result to a compressed CSV. Cite
[Kusne et al. (2020)](https://doi.org/10.1038/s41467-020-19597-w) and
[Long et al. (2007)](https://doi.org/10.1063/1.2755487) when reusing the data.

The uncompressed CSV SHA-256 is `e0de55e614c34e2c12a0f663fa58b2787bd576d21ed3ef006f3dc994b861f944`.
The [original NIST ZIP](https://data.nist.gov/od/ds/mds2-2480/CAMEO_NComm-master.zip) has SHA-256
`4e1633fdda8dd70e8244b0af1e19d368b1ed2770cf6d808212bbc18fa97d47e7`.
The [XRD case study](../../../examples/notebooks/case_studies/active_learning/fegapd_xrd_peak_boundary.ipynb)
uses the measured intensities to derive its peak criterion.

```sh
python -m benchmarks.cross_library.case_studies.export_fegapd_xrd \
    CAMEO_NComm-master.zip fegapd-xrd-window.csv.gz
```

## Equipment transfer and HTEM thin-film catalogs

| Snapshot | Data and processing |
| --- | --- |
| `lpbf_ti64_transfer-catalog.csv.gz` | 35 rows retained from the v1.1 LPBF workbook for untreated Ti-6Al-4V, transverse tensile tests at 25 °C, and the Ali/AM250, Mierzejewska/M280, and Xu/280HL study-machine pairs. Grouping equal power, speed, layer thickness, and hatch spacing within each pair gives 33 settings. The catalog retains the source Excel rows and the mean yield strength and elongation. |
| `htem_znnicoo-catalog.csv.gz` | 175 locations with both electrical and optical properties from four public Zn–Ni–Co–O libraries (7523, 7536, 7541, 7542). The catalog joins library deposition settings to each sample ID, renormalizes the reported ZnO/NiO/CoO XRF concentrations, and keeps the database's visible transmittance and conductivity. One of 176 locations lacks conductivity. |

The LPBF workbook is from [Dovgyy, Santos Maldonado, and Pham](https://doi.org/10.5281/zenodo.6514897)
(CC BY 4.0). Original studies are identified in the workbook by citation and rows.
The HTEM data are from [Zakutayev et al. and HTEM DB](https://doi.org/10.7799/1407128)
([data paper](https://doi.org/10.1038/sdata.2018.53), CC BY 4.0). The HTEM snapshot was acquired
on 2026-12-08. Source metadata and SHA-256 of the uncompressed CSVs are recorded in the
[catalog manifest](material-catalogs.json). The HTEM API can update public records over time.

To rebuild the catalogs, download the pinned LPBF v1.1 workbook linked in the manifest and run:

```sh
python -m pip install -e ".[dataframe]" openpyxl
python -m benchmarks.cross_library.case_studies.export_process_case_data \
    --lpbf-workbook lpbf.xlsx --htem-cache htem-api-cache --download-htem --output process-catalogs
```

Omit `--download-htem` to rebuild from the cached API responses. The
[LPBF transfer](../../../examples/notebooks/case_studies/manufacturing/lpbf_titanium_process_transfer.ipynb)
and [HTEM thin-film](../../../examples/notebooks/case_studies/manufacturing/htem_thin_film_process_multiobjective.ipynb)
notebooks read the bundled CSVs offline.

## LPBF optical regime and WBM screening catalogs

| Snapshot | Data and processing |
| --- | --- |
| `lpbf_optical_regimes-catalog.csv.gz` | 120 conditions from 12 cubes (six each of 316L and Ti–6Al–4V). Features are the medians across laser scan intervals of the per-interval median, 90th–10th percentile span, and standard deviation on each photodiode channel. The binary outcome groups the microscopy annotations CT, T, TK, and K against C. |
| `wbm_mp_history-catalog.csv.gz` | Historical Materials Project v2022.10.28 formation energies for compatible chemical systems and their subsystems. Each distinct composition retains the MP entry with the lowest formation energy per atom. |
| `wbm_oxide_screening-catalog.csv.gz` | 389 WBM step-3 crystals containing oxygen and one or two elements from the list in the exporter. Each row includes atomic fractions, an MP-only hull reference, and the published corrected DFT energy relative to the fixed MP hull. Crystal IDs distinguish polymorphs. |

The LPBF optical signals are from [Masinelli, Zenodo](https://doi.org/10.5281/zenodo.13380755)
(CC BY 4.0). The microscopy observations and the condition crosswalk are from the
[pinned study supplement](https://github.com/GiulioMa/LPBF-SmartAM-Optical-Data/tree/50ccb1bab03c626cb9f83d9c4f44182f58dda439)
for [Masinelli et al.](https://doi.org/10.1016/j.addma.2025.104677). The bundled LPBF table contains
derived signal features and the grouped regime outcome.

Both crystal tables derive from [Matbench Discovery on Figshare](https://doi.org/10.6084/m9.figshare.22715158)
(CC BY 4.0). The MP hull reference in the candidate inputs uses historical MP data only.
The DFT outcome is the value published by the benchmark. The source downloads, workbook versions,
and checksums are recorded in the [catalog manifest](material-catalogs.json).

To regenerate from the pinned inputs, download the archives and the three workbooks listed in the
manifest, then run:

```sh
python -m pip install -e ".[dataframe]" openpyxl
python -m benchmarks.cross_library.case_studies.export_lpbf_regimes \
    --signals "Neuchatel data.zip" --supplement lpbf-workbooks --output screening-catalogs
python -m benchmarks.cross_library.case_studies.export_wbm_screening \
    --mp-energies 2023-01-10-mp-energies.csv.gz --wbm-summary 2023-12-13-wbm-summary.csv.gz \
    --output screening-catalogs
```

The [LPBF optical regime notebook](../../../examples/notebooks/case_studies/manufacturing/lpbf_optical_regime_active_learning.ipynb)
and [WBM screening notebook](../../../examples/notebooks/case_studies/materials/wbm_oxide_cost_aware_screening.ipynb)
use these bundles offline.

## NASA Milling Wear catalog

`nasa_milling_wear-catalog.csv.gz` retains all 146 runs with measured flank wear
(VB) from the 167 runs in [NASA Milling Wear](https://data.nasa.gov/dataset/milling-wear).
The data were contributed by A. Agogino and K. Goebel, BEST Lab at UC Berkeley
(2007), to the NASA Prognostics Data Repository. NASA's data portal lists the
U.S. government works terms. The catalog preserves case, cut sequence, original
elapsed-time values, depth, feed, material code and measured wear.
The source ZIP and the derived CSV checksums are pinned in the
[catalog manifest](material-catalogs.json).

```sh
python -m benchmarks.cross_library.case_studies.export_nasa_milling mill.zip --output screening-catalogs
```

The [tool-wear notebook](../../../examples/notebooks/case_studies/manufacturing/nasa_milling_wear_temporal_learning.ipynb)
uses the archived inspection opportunities in chronological order, with case 1–4
as historical training tools and case 9–12 as the separate evaluation tools.

## WBM initial geometries and JARVIS paired band gaps

`wbm_initial_geometry-catalog.csv.gz` joins the original 389 WBM candidates
to the unrelaxed structures from [Matbench Discovery](https://doi.org/10.6084/m9.figshare.22715158)
(CC BY 4.0). The initial-structure gzip downloaded from StructureCloud/WBM has
the same MD5 as the official initial structure file (Figshare file 53161835).
The five descriptors use the periodic initial cells: volume per atom, and mean
and population standard deviation of each non-oxygen atom's nearest oxygen
distance and oxygen coordination number (cutoff 1.25 times its nearest distance).
The 389 IDs and atomic fractions are checked against the existing candidate catalog.

`jarvis_band_gap_fidelity-catalog.csv.gz` combines the OptB88vdW and TB-mBJ
band-gap targets from [NIST's JARVIS Leaderboard](https://github.com/usnistgov/jarvis_leaderboard)
with chemical formulas joined by JARVIS ID from
[Choudhary's DiffractGPT JARVIS dataset](https://huggingface.co/datasets/knc6/diffractgpt_jarvis_dft).
Only the formula text is used from the latter source.
The derived CSV includes six composition statistics, the ID, formula, and two
band gaps. It excludes relaxed-geometry quantities. Identical duplicate
targets across upstream train/validation/test maps are deduplicated, and
384 IDs are chosen by hash from all IDs with both targets and composition.
The JARVIS data paper is [Choudhary et al.](https://doi.org/10.1038/sdata.2018.82).
All input URLs and hashes are recorded in the [catalog manifest](material-catalogs.json).

With the pinned inputs from the manifest, run:

```sh
python -m pip install -e ".[dataframe]" ase pyarrow
python -m benchmarks.cross_library.case_studies.export_wbm_initial_geometry \
    --initial-structures wbm-init-structs.jsonl.gz \
    --candidates benchmarks/cross_library/data/wbm_oxide_screening-catalog.csv.gz \
    --output screening-catalogs
python -m benchmarks.cross_library.case_studies.export_jarvis_band_gaps \
    --opt dft_3d_optb88vdw_bandgap.json.zip --mbj dft_3d_mbj_bandgap.json.zip \
    --composition-train train-00000-of-00001.parquet \
    --composition-test test-00000-of-00001.parquet --output screening-catalogs
```

The [WBM screening notebook](../../../examples/notebooks/case_studies/materials/wbm_oxide_cost_aware_screening.ipynb)
and [JARVIS multi-fidelity notebook](../../../examples/notebooks/case_studies/materials/jarvis_band_gap_multi_fidelity.ipynb)
read the bundled snapshots offline.
