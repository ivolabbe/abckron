"""Release catalogs of aperpy, SExtractor and DJA: format detection, reading, conversion and use by `abckron run`."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from abckron.catalogs import detect_format, prepare_catalog, read_any, to_abckron

RA, DEC = np.array([34.001, 34.002, 34.003]), np.array([-5.001, -5.002, -5.003])


def _sextractor() -> Table:
    return Table({"NUMBER": [1, 2, 3], "ALPHA_J2000": RA, "DELTA_J2000": DEC, "X_IMAGE": [10.0, 20.0, 30.0],
                  "Y_IMAGE": [5.0, 6.0, 7.0], "FLUX_AUTO": [1.0, 2.0, 3.0], "FLAGS": [0, 3, 4]})


def _dja() -> Table:
    return Table({"id": [7, 8, 9], "ra": RA, "dec": DEC, "flag": [0, 1, 0], "f444w_flux_aper_1": [1.0, 2.0, 3.0],
                  "apcorr_1": [1.2, 1.3, 1.1]})


def _aperpy() -> Table:
    return Table({"id": [1, 2, 3], "ra": RA, "dec": DEC, "use_phot": [1, 0, 1], "use_aper": [0.32, 0.32, 0.48],
                  "use_circle": [1, 0, 1], "tot_cor": [1.56, 2.0, 1.36]})


def test_detect_format():
    assert detect_format(_aperpy()) == "aperpy"
    assert detect_format(_sextractor()) == "sextractor"
    assert detect_format(_dja()) == "dja"
    with pytest.raises(ValueError, match="not recognized"):
        detect_format(Table({"a": [1], "b": [2]}))


def test_sextractor_conversion_keeps_flags_below_4():
    out = to_abckron(_sextractor(), "sextractor")
    assert list(out["id"]) == [1, 2, 3] and list(out["use_phot"]) == [1, 1, 0]
    assert np.allclose(out["ra"], RA) and out.meta["RA_COL"] == "ALPHA_J2000"
    alt = _sextractor()
    alt.rename_columns(["ALPHA_J2000", "DELTA_J2000"], ["X_WORLD", "Y_WORLD"])
    alt.remove_column("FLAGS")
    out = to_abckron(alt, "sextractor")
    assert out.meta["RA_COL"] == "X_WORLD" and list(out["use_phot"]) == [1, 1, 1]


def test_read_fits_ldac_ascii_head_and_plain_fits(tmp_path: Path):
    t = _sextractor()
    ldac = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(Table({"Field Header Card": ["SIMPLE = T"]}),
                                                             name="LDAC_IMHEAD"),
                         fits.BinTableHDU(t, name="LDAC_OBJECTS")])
    ldac.writeto(tmp_path / "ldac.cat")
    assert read_any(tmp_path / "ldac.cat").colnames == t.colnames
    t.write(tmp_path / "fits1.fits")
    assert detect_format(read_any(tmp_path / "fits1.fits")) == "sextractor"
    lines = [f"#   {k + 1} {c}  description" for k, c in enumerate(t.colnames)]
    lines += [" ".join(str(v) for v in row) for row in t]
    (tmp_path / "ascii.cat").write_text("\n".join(lines) + "\n")
    r = read_any(tmp_path / "ascii.cat")
    assert detect_format(r) == "sextractor" and np.allclose(r["ALPHA_J2000"], RA)


def test_prepare_catalog(tmp_path: Path):
    _aperpy().write(tmp_path / "super.fits")
    path, fmt = prepare_catalog(tmp_path / "super.fits", tmp_path / "out")
    assert fmt == "aperpy" and path == tmp_path / "super.fits"          # read as it is
    _dja().write(tmp_path / "dja_phot_apcorr.fits")
    path, fmt = prepare_catalog(tmp_path / "dja_phot_apcorr.fits", tmp_path / "out", name="dja.fits")
    t = Table.read(path)
    assert fmt == "dja" and path.name == "dja.fits" and list(t["id"]) == [7, 8, 9] and set(t["use_phot"]) == {1}


def test_build_config_with_a_sextractor_catalog(tmp_path: Path):
    from test_auto import _image, _touch

    from abckron.auto import build_config
    img = tmp_path / "img"
    img.mkdir()
    _touch(img, "x-f277w_sci.fits", "x-f277w_wht.fits", "x-f444w_wht.fits")
    _image(img / "x-f444w_sci.fits", "10.0*nanoJansky")
    _sextractor().write(tmp_path / "sex.fits")
    cfg, _ = build_config(img, tmp_path / "out", "fld", tmp_path / "sex.fits", None, 2)
    assert Path(cfg.catalog.path) == tmp_path / "out" / "catalog_abckron.fits"
    assert cfg.catalog.select == "use_phot == 1" and cfg.catalog.xy_offset == "wcs"
    assert cfg.photometry.ee_norm == pytest.approx(0.96) and cfg.photometry.ee_floors == ()
