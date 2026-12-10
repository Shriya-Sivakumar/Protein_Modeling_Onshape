from Bio.PDB import MMCIFParser
from proteinlib import *

# Load 9bht structure
parser = MMCIFParser()
structure = parser.get_structure('9bht', 'proteins/9bht.cif')

# Get chain A residues
chains = list(structure.get_chains())
chain_A = chains[0]
residues = list(chain_A.get_residues())

print(f"Total residues in chain {chain_A.id}: {len(residues)}")
print("\nFirst 10 residue numbers:")
for i, res in enumerate(residues[:10]):
    resnum = res.get_id()[1]
    resname = res.get_resname()
    print(f"  Index {i}: Residue number {resnum} ({resname})")

print("\nLast 10 residue numbers:")
for i, res in enumerate(residues[-10:], len(residues)-10):
    resnum = res.get_id()[1]
    resname = res.get_resname()
    print(f"  Index {i}: Residue number {resnum} ({resname})")

# Check for gaps
resnum_list = [res.get_id()[1] for res in residues]
print(f"\nFirst residue number: {resnum_list[0]}")
print(f"Last residue number: {resnum_list[-1]}")

# Check if consecutive
gaps = []
for i in range(len(resnum_list)-1):
    if resnum_list[i+1] - resnum_list[i] != 1:
        gaps.append((resnum_list[i], resnum_list[i+1]))

if gaps:
    print(f"\nGaps found: {len(gaps)} gaps")
    for i, (r1, r2) in enumerate(gaps[:5]):
        print(f"  Gap {i+1}: from {r1} to {r2}")
else:
    print("\nNo gaps - residues are consecutive")
