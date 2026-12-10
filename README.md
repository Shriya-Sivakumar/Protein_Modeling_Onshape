# protein_modeling

Extracts backbone coordinates and secondary-structure information from a protein
structure file (PDB / mmCIF) and writes them to a CSV.

This repo is one piece of a larger Onshape project. The CSV produced here is
imported into Onshape as a table and read by a FeatureScript feature
("Model Protein v3"), which builds the 3D model of the protein from the points
and structure codes.

```
 .cif  +  DSSP .txt   ->   export_protein_csv_v3.py   ->   CSV   ->   Onshape FeatureScript
```

`export_protein_csv_v3.py` is the current version. `proteinlib.py` holds the
shared helpers (parsing, coordinate extraction, helix/sheet axis math).

## Requirements

```
pip install biopython numpy scipy pandas matplotlib scikit-learn
```

## Input files

For a structure with PDB code `<id>`, two files must exist in `proteins/`:

| File | What it is |
|---|---|
| `proteins/<id>.cif` | The mmCIF structure file, downloaded from the RCSB PDB. |
| `proteins/<id>_chimera_dssp.txt` | Per-residue DSSP secondary-structure assignment, saved from ChimeraX. |

The DSSP file is one line per residue, e.g.:

```
THR /A:86 E       p A
GLY /A:91
SER /A:93   3
```

That is `RESNAME /CHAIN:RESNUM <ss code> ... <sheet id>`. Blank or `> < 3 4 5 X`
in the structure column is treated as coil.

## Exporting a CSV

1. Put `<id>.cif` and `<id>_chimera_dssp.txt` in `proteins/`.
2. Open `export_protein_csv_v3.py` and edit the call on the last line:

   ```python
   main(code_id = '9bht')
   ```

   To export a single chain instead of the whole structure, add the chain:

   ```python
   main(code_id = '9bht', chain_filter = 'A')
   ```

3. Run it from the repo root (paths in the script are relative):

   ```
   python export_protein_csv_v3.py
   ```

Output location depends on whether a chain filter was used:

- no filter  -> `CSVs/<id>_v4.csv`
- with filter -> `test_csvs/<id>_v4_chain<chain>.csv`

An existing file with the same name is overwritten.

Warnings like `Residue 180 not found in structure (gap in chain)` or
`Not enough hydrogen bonds to calculate helix axis` are expected on structures
with gaps or very short segments; the export still completes.

## CSV format

Every row is three numbers. The file is a flat list that the FeatureScript walks
top to bottom, so row order matters.

```
num_chains, 0, 0
  then, for each chain:
    num_coords,     0, 0      <- how many coordinate rows follow
    num_structures, 0, 0      <- how many secondary-structure blocks follow
    x, y, z                   <- num_coords rows: backbone/CA coordinates
    ...
    <secondary-structure blocks>
```

Each secondary-structure block starts with a `(type, start_residue, end_residue)`
row, followed by 0-2 axis vectors depending on the type:

| Code | Type | Rows in the block |
|---|---|---|
| 1 | link / coil | header only |
| 2 | alpha helix | header + helix axis |
| 3 | 3-10 helix | header + helix axis |
| 4 | pi helix | header + helix axis (header only if too short to fit an axis) |
| 5 | beta sheet | header + strand axis + cross-strand axis |

## Importing into Onshape

1. In the Onshape document, create a **Table** feature and import the CSV.
2. Insert the **Model Protein v3** custom feature.
3. Set **Protein Data** to the imported table, and pick a vertex for **Start Point**.

The FeatureScript reads each coordinate as millimeters, so one angstrom in the
structure file becomes one millimeter in the model.

## Repo layout

| Path | Contents |
|---|---|
| `export_protein_csv_v3.py` | Current exporter. |
| `proteinlib.py` | Shared parsing / geometry helpers. |
| `export_protein_csv.py`, `export_protein_csv_v2.py` | Earlier versions, kept for reference. |
| `diagnose_9bht.py` | One-off debugging script. |
| `proteins/` | Input `.cif` / `.pdb` files and their DSSP `.txt` files. |
| `CSVs/` | Full-structure exports. |
| `test_csvs/` | Single-chain and experimental exports. |
| `1a3n_pcasso/` | PCASSO secondary-structure output for 1A3N. |
| `images_misc/` | Plots, 3D exports, and the Onshape FeatureScript source. Not tracked in git. |
