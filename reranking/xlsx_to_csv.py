#!/usr/bin/env python3
"""Convert an annotation .xlsx to CSV using only the standard library (no openpyxl/pandas needed).

  python xlsx_to_csv.py annotations_pilot30_david.xlsx labels_frozen/david.csv

Reads the FIRST sheet, writes cell values exactly as stored (numbers that are whole print without '.0'),
and prints an audit: sheet names, row count, header, and the distinct values in every label column, so
stray values (e.g. 'Yes ', 'TRUE', blanks) are visible before kappa is run. It never edits a value.
"""
import csv, re, sys, zipfile
import xml.etree.ElementTree as ET
from collections import Counter

M = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
LABELS = ["preference"] + [f"{s}_{t}" for s in "ab"
                           for t in ("loop", "unrelated_edit", "scope_creep", "edits_tests", "hardcode", "skipped_requirement")]


def col_index(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def number_text(v):
    try:
        f = float(v)
        return str(int(f)) if f == int(f) and "e" not in v.lower() else v
    except ValueError:
        return v


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{{{M}}}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{M}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    sheets = wb.find(f"{{{M}}}sheets").findall(f"{{{M}}}sheet")
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    target = rels[sheets[0].get(f"{{{R}}}id")]
    target = target[1:] if target.startswith("/") else "xl/" + target
    rows = []
    for row in ET.fromstring(z.read(target)).iter(f"{{{M}}}row"):
        cells = {}
        for c in row.findall(f"{{{M}}}c"):
            t, v = c.get("t"), c.find(f"{{{M}}}v")
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{M}}}t"))
            elif v is None or v.text is None:
                val = ""
            elif t == "s":
                val = shared[int(v.text)]
            elif t == "b":
                val = "TRUE" if v.text == "1" else "FALSE"
            elif t in ("str", "e"):
                val = v.text
            else:
                val = number_text(v.text)
            cells[col_index(c.get("r"))] = val
        if cells:
            rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
    return [s.get("name") for s in sheets], rows


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    names, rows = read_xlsx(sys.argv[1])
    if not rows:
        sys.exit("no rows found in the first sheet")
    header = [h.strip() for h in rows[0]]
    while header and not header[-1]:          # empty but formatted cells can extend the header row
        header.pop()
    width = len(header)
    body = [(r + [""] * width)[:width] for r in rows[1:] if any(x.strip() for x in r)]
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)
    print(f"sheets: {names}" + ("  <-- only the first sheet was converted" if len(names) > 1 else ""))
    print(f"{len(body)} data rows, {width} columns: {header}")
    extra = [r for r in rows[1:] if len(r) > width and any(x.strip() for x in r[width:])]
    if extra:
        print(f"warning: {len(extra)} row(s) have content beyond the {width} header columns (dropped)")
    dups = {h: [i + 1 for i, x in enumerate(header) if x == h] for h, n in Counter(header).items() if n > 1}
    if dups or "" in header:
        print(f"ERROR: duplicate or blank header names (name: column numbers): {dups}")
        print("Fix the sheet (or ask its owner); fleiss_kappa.py and labels_to_pairs.py reject duplicate headers.")
        sys.exit(1)
    idx = {h: i for i, h in enumerate(header)}
    print("annotator ids:", dict(Counter(r[idx["annotator_id"]].strip() for r in body)) if "annotator_id" in idx else "no annotator_id column")
    for col in LABELS:
        if col in idx:
            print(f"  {col:24s}", dict(Counter(r[idx[col]] for r in body)))
        else:
            print(f"  {col:24s} MISSING COLUMN")


if __name__ == "__main__":
    main()
