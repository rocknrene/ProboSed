"""
Rebuild an FPI catalog from cached OCR text with the packaged classifier and
compare it record by record with an exported catalog CSV.

Usage:
    python validation/rebuild_catalog.py 405 CORC0019_ocr.txt fpi_catalog_exp405.csv
    python validation/rebuild_catalog.py 308 CORU1322_ocr.txt fpi_catalog_exp308.csv

The OCR cache is the text the VCD_FPI notebook saves (pages joined by a
"<<<PAGE>>>" line). Exp 386 is read from the PDF text layer instead:
    python validation/rebuild_catalog.py 386 M0081_VCD.pdf fpi_catalog_exp386.csv

Against the exported catalogs, the current classifier differs in 1 of 88
Exp 405 records (828.0 m: "rubble" is classified as drilling disturbance) and
2 of 43 Exp 308 records (157.8 m: "homogeneous" sets no flag; 214.1 m:
"though not folding" is negated).
"""
import sys
import numpy as np
import pandas as pd
from probosed.core_ml import labeler

# Columns compared between the exported and rebuilt catalogs
KEY = ["depth_m", "FPI", "process_flag", "drilling_artifact"]


def rebuild(exp, source):
    """Rebuild one expedition's catalog with the packaged classifier."""
    if exp == "386":
        # Exp 386 VCDs are born-digital: read the PDF text layer directly
        df = labeler.Exp386MinerV2(expedition=exp).parse_pdf(source)
    else:
        # Exp 308/343/405: split the cached OCR text back into pages
        pages = open(source, encoding="utf-8").read().split("\n<<<PAGE>>>\n")
        miner = labeler.JCORESMiner if exp in ("343", "405") else labeler.StraterMiner
        df = miner(expedition=exp).parse_pages(pages)
    # Add facies code, deformation class and theta, as the notebook does
    return labeler.fpi_to_deformation_catalog(df)


def norm(d):
    """Comparable copy of a catalog: key columns, numeric FPI, boolean artifact flag."""
    d = d[KEY].copy()
    d["FPI"] = pd.to_numeric(d["FPI"], errors="coerce")
    d["drilling_artifact"] = d["drilling_artifact"].astype(str).str.lower() == "true"
    return d.reset_index(drop=True)


def main(exp, source, exported_csv):
    """Print every record whose depth, FPI, flag or artifact status differs."""
    # Rebuild from source and load the exported catalog
    rebuilt, exported = rebuild(exp, source), pd.read_csv(exported_csv)
    A, B = norm(exported), norm(rebuilt)
    print(f"Exp {exp}: exported {len(A)} records, rebuilt {len(B)}")

    # A record-by-record comparison needs the same records in the same order
    if len(A) != len(B):
        print("Record counts differ; compare by depth before trusting the diff.")
        return 1

    # Rows where any key column differs (NaN compared as a sentinel value)
    diff = (A.fillna(-9).round(3) != B.fillna(-9).round(3)).any(axis=1)
    print(f"{int(diff.sum())} of {len(A)} records differ")
    for i in np.flatnonzero(diff):
        print(f"  {A.depth_m[i]:.2f} m: FPI {A.FPI[i]} {A.process_flag[i]} -> FPI {B.FPI[i]} "
              f"{B.process_flag[i]} | {str(rebuilt.raw_text[i])[:100]}")
    return 0


if __name__ == "__main__":
    # Usage text (the module docstring) if the arguments are wrong
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
