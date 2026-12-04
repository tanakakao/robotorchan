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
