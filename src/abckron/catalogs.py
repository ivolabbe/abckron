"""Release catalogs of other pipelines: format detection and conversion to the columns abckron reads.

abckron matches its detections to a release catalog by position and selects rows with `[catalog] select`; it reads
the columns `id`, `ra`, `dec` and those of the select expression. An aperpy SUPER catalog is read as it is (its
`use_phot` flag and the point-source floors 1/EE of `use_aper`, `use_circle`, `tot_cor`). Other catalogs are
converted to a small table with `id`, `ra`, `dec` and `use_phot`:

- SExtractor (FITS_1.0, FITS_LDAC or ASCII_HEAD): `NUMBER`, the first of `ALPHA_J2000` / `DELTA_J2000`,
  `ALPHA_SKY` / `DELTA_SKY`, `X_WORLD` / `Y_WORLD`; `use_phot` = `FLAGS` < 4 (no saturated, truncated or
  overflowed sources), or 1 without a `FLAGS` column.
- DJA / grizli (`<field>-grizli-<version>-fix_phot_apcorr.fits`): `id`, `ra`, `dec`; `use_phot` = 1 (the catalog
  has no quality flag that abckron could use; its `flag` is the SEP extraction flag).

The format is detected from the column names (`detect_format`).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

log = logging.getLogger(__name__)

FORMATS = ("aperpy", "sextractor", "dja")
APERPY_COLUMNS = ("id", "ra", "dec", "use_phot", "use_aper", "use_circle", "tot_cor")
SEXTRACTOR_RADEC = (("ALPHA_J2000", "DELTA_J2000"), ("ALPHA_SKY", "DELTA_SKY"), ("X_WORLD", "Y_WORLD"))
SEXTRACTOR_FLAGS_MAX = 4                   # FLAGS < 4: keep sources with neighbors (1) or blended (2)
FITS_SUFFIXES = (".fits", ".fit", ".fts", ".ldac", ".cat.fits")


def read_any(path: Path | str) -> Table:
    """A catalog file: FITS (the first table, or LDAC_OBJECTS of a FITS_LDAC file), a SExtractor ASCII_HEAD
    catalog, or any table astropy reads (ECSV, CSV, ...)."""
    path = Path(path)
    with open(path, "rb") as f:
        is_fits = f.read(6) == b"SIMPLE"
    if is_fits:
        with fits.open(path, memmap=True) as hdul:
            names = [h.name for h in hdul]
            if "LDAC_OBJECTS" in names:
                return Table(hdul["LDAC_OBJECTS"].data)
            first = next((k for k, h in enumerate(hdul) if isinstance(h, fits.BinTableHDU | fits.TableHDU)), None)
            if first is None:
                raise ValueError(f"{path}: no table extension")
            return Table(hdul[first].data)
    with open(path, encoding="ascii", errors="replace") as f:
        head = f.readline()
    if head.startswith("#") and len(head.split()) >= 3 and head.split()[1].isdigit():
        return Table.read(path, format="ascii.sextractor")
    return Table.read(path)


def detect_format(table: Table) -> str:
    """"aperpy", "sextractor" or "dja" from the column names.

    Raises:
        ValueError: the columns match none of the formats.
    """
    cols = set(table.colnames)
    if set(APERPY_COLUMNS) <= cols:
        return "aperpy"
    if "NUMBER" in cols and any(set(pair) <= cols for pair in SEXTRACTOR_RADEC):
        return "sextractor"
    if {"id", "ra", "dec"} <= cols and any(c.endswith(("flux_aper_1", "apcorr_1", "flux_auto")) for c in cols):
        return "dja"
    raise ValueError("catalog format not recognized: expected an aperpy SUPER catalog "
                     f"(columns {', '.join(APERPY_COLUMNS)}), a SExtractor catalog (NUMBER, ALPHA_J2000, DELTA_J2000) "
                     "or a DJA/grizli catalog (id, ra, dec, *_flux_aper_1)")


def to_abckron(table: Table, fmt: str) -> Table:
    """The columns abckron reads (`id`, `ra`, `dec`, `use_phot`) of a SExtractor or DJA catalog."""
    if fmt == "sextractor":
        ra_col, dec_col = next(pair for pair in SEXTRACTOR_RADEC if set(pair) <= set(table.colnames))
        ids = np.asarray(table["NUMBER"], np.int64)
        use = (np.asarray(table["FLAGS"]) < SEXTRACTOR_FLAGS_MAX if "FLAGS" in table.colnames
               else np.ones(len(table), bool))
    elif fmt == "dja":
        ra_col, dec_col = "ra", "dec"
        ids = np.asarray(table["id"], np.int64)
        use = np.ones(len(table), bool)
    else:
        raise ValueError(f"no conversion for format {fmt!r} (aperpy catalogs are read as they are)")
    out = Table({"id": ids, "ra": np.asarray(table[ra_col], float), "dec": np.asarray(table[dec_col], float),
                 "use_phot": use.astype(np.int16)})
    out.meta.update({"FORMAT": fmt, "RA_COL": ra_col, "DEC_COL": dec_col})
    return out


def prepare_catalog(path: Path | str, out_dir: Path | str, fmt: str = "auto",
                    name: str = "catalog_abckron.fits") -> tuple[Path, str]:
    """The catalog file for `[catalog] path`: an aperpy catalog itself, otherwise its conversion in `out_dir`.

    Args:
        path: The release catalog.
        out_dir: Directory for the converted catalog.
        fmt: "auto" (detect), "aperpy", "sextractor" or "dja".
        name: File name of the converted catalog.

    Returns:
        (path to use, format).
    """
    path = Path(path)
    table = read_any(path)
    fmt = detect_format(table) if fmt == "auto" else fmt
    if fmt not in FORMATS:
        raise ValueError(f"format must be 'auto' or one of {FORMATS}, not {fmt!r}")
    if fmt == "aperpy":
        log.info("catalog %s: aperpy SUPER catalog (%d rows), used as it is", path.name, len(table))
        return path, fmt
    out = to_abckron(table, fmt)
    out.meta["SOURCE"] = str(path.name)
    dest = Path(out_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.write(dest, overwrite=True)
    log.info("catalog %s: %s format, %d rows (%d with use_phot = 1; RA, Dec from %s, %s) -> %s", path.name, fmt,
             len(out), int(out["use_phot"].sum()), out.meta["RA_COL"], out.meta["DEC_COL"], dest)
    return dest, fmt
