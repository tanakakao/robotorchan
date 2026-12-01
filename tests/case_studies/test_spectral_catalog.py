"""Test the integrity and alignment of the corn spectral snapshot."""

import gzip
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.notebooks.case_studies._shared.spectra import load_corn_spectra  # noqa: E402

SNAPSHOT = ROOT / "benchmarks/cross_library/data/corn-perten.csv.gz"


def test_corn_spectra_align_with_reference_moisture():
    wavelengths, spectra, moisture = load_corn_spectra(SNAPSHOT)
    np.testing.assert_array_equal(wavelengths, np.arange(950, 1651, 5))
    assert spectra.shape == (150, 141)
    assert spectra.index.is_unique and spectra.index.equals(moisture.index)
    assert moisture.loc["CornWholePerten0001"] == pytest.approx(16.99085045)


def test_changed_corn_source_is_rejected(tmp_path):
    path = tmp_path / SNAPSHOT.name
    path.write_bytes(gzip.compress(b"ID,Moisture,950\nsynthetic,0,0\n"))
    with pytest.raises(ValueError, match="does not match"):
        load_corn_spectra(path)
