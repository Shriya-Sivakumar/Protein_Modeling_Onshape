# Description: A library of functions to extract and manipulate protein data from PDB files.
from Bio.PDB import MMCIFParser, PDBParser, NeighborSearch
from Bio.PDB.vectors import calc_angle, calc_dihedral
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import pandas as pd
from scipy.interpolate import splprep, splev, CubicSpline
from sklearn.decomposition import PCA

#Returns structure (a list of chains) as a Biopython structure object.
#Params: path = str, valid path to pdb file
#        code_PDB = str, PDB id of molecule
#@requires: file must be '.pdb' file
def get_chain_structure_pdb(path, code_PDB):
    assert('pdb' in path)
    pdbparser = PDBParser()
    structure = pdbparser.get_structure(code_PDB, path)
    return structure

#Returns structure (a list of chains) as a Biopython structure object.
#Params: path = str, valid path to mmcif file
#        code_PDB = str, PDB id of molecule
#@requires: file must be '.cif' file
def get_chain_structure_mmcif(path, code_pdb):
    assert('cif' in path)
    mmcifparser = MMCIFParser()
    structure = mmcifparser.get_structure(code_pdb, path)
    return structure

#Returns the number of chains in given pdb file
#Structure must be obtained from get_chain_structure() function
def num_chains(structure):
    return len(list(structure.get_chains()))

#Returns a list of all residues in a given chain_id
#Params: chain_id_num = int, index of desired chain counting from 0
#in alphabetical order, i.e. A = 0, B = 1, C = 2, etc.
#        structure = structure obtained from get_chain_structure()
#@requires 0 <= chain_id_num < num_chains()
def get_chain_residues(structure, chain_id_num):
    chains = structure.get_chains()
    chain_list = list(chains)
    residues = chain_list[chain_id_num].get_residues()
    residue_list = list(residues)
    return residue_list

#Returns a list of the desired sequence of residues from given
#list of residues.
#Params: start = int, pdb id of first residue in sequence
#        end = int, pdb id of last residue in sequence
#        residues = list of residues returned from get_chain_residues()
#@requires 0 < start <= end < len(residues)
def get_sequence_from_residues(start, end, residues, shift_start = 1):
    """
    Returns a sequence of residues between start and end residue NUMBERS.
    Works with discontinuous chains and non-1 starting residues.
    """
    residue_seq = []
    # Create a map of residue number to residue object
    residue_map = {res.get_id()[1]: res for res in residues}
    
    for resnum in range(start, end):
        if resnum in residue_map:
            residue_seq.append(residue_map[resnum])
        else:
            print(f"Warning: Residue {resnum} not found in structure (gap in chain)")
    
    return residue_seq

#Returns a list containing the coordinates of CA in the residue sequence
#Params: residues = list of residues of type residue
def get_CA_coordinates(residues):
    coordinates = []
    CA_index = 1
    for residue in residues:
        atoms = list(residue.get_atoms())
        if len(atoms)>=2:
            coordinates.append(atoms[1].get_coord())
    return coordinates

#Returns a list containing the coordinates of C and CA in the residue sequence
#Params: residues = list of residues of type residue
def get_C_CA_coordinates(residues):
    coordinates = []
    C_index = 2
    CA_index = 1
    for residue in residues:
        atoms = list(residue.get_atoms())
        coordinates.append(atoms[CA_index].get_coord())
        coordinates.append(atoms[C_index].get_coord())
    return coordinates

#Not the best spiral
#Returns a list containing the coordinates of N and CA in the residue sequence
#Params: residues = list of residues of type residue
def get_N_CA_coordinates(residues):
    coordinates = []
    N_index = 0
    CA_index = 1
    for residue in residues:
        atoms = list(residue.get_atoms())
        coordinates.append(atoms[N_index].get_coord())
        coordinates.append(atoms[CA_index].get_coord())
    return coordinates

#NOT the best spiral
#Returns a list containing the coordinates of N and C in the residue sequence
#Params: residues = list of residues of type residue
def get_N_C_coordinates(residues):
    coordinates = []
    N_index = 0
    C_index = 2
    for residue in residues:
        atoms = list(residue.get_atoms())
        coordinates.append(atoms[N_index].get_coord())
        coordinates.append(atoms[C_index].get_coord())
    return coordinates

#Returns a list containing the coordinates of the protein backbone atoms
#N-C-CA in the residue sequence
#Params: residues = list of residues of type residue
def get_backbone_coordinates(residues):
    coordinates = []
    for residue in residues:
        atoms = list(residue.get_atoms())
        # print(str(residue.get_resname()) + ":")
        for i in range(3):
            coordinates.append(atoms[i].get_coord())
    return coordinates


#Plots a list of coordinates in 3d using matplot lib.
#Params: atoms = 2d list, must be a 2d list of size n where each entry
#must be of len() = 3 for the x, y, and z coordinates of the atoms
def plot_atoms_3d(atoms):
    atoms_np = np.array(atoms)
    x = atoms_np[:, 0]
    y = atoms_np[:, 1]
    z = atoms_np[:, 2]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(x, y, z)

    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    ax.set_zlabel('Z Label')

    plt.show()

#Same as plot_atoms_3d but will trace a line through the provided coordinates
#rather than plot circles.
#@requires 2d list with each list entry of size 3 (for x, y, z coordinates)
def trace_atoms_3d(atoms):
    atoms_np = np.array(atoms)
    x = atoms_np[:, 0]
    y = atoms_np[:, 1]
    z = atoms_np[:, 2]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # ax.scatter(x, y, z)
    ax.plot(x, y, z)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.show()

#plot cooridnates of atoms and trace out spline through out coordinates
#Returns coordinates of spline
#@requires 2d list with each list entry of size 3 (for x, y, z coordinates)
def trace_spline_3d(atoms, color, k_val):
    atoms_np = np.array(atoms)
    x = atoms_np[:, 0]
    y = atoms_np[:, 1]
    z = atoms_np[:, 2]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    tck, u = splprep([x, y, z], s=0, k=k_val)
    t = np.linspace(0, 1, len(x))
    new_t = np.linspace(0, 1, 1000)
    new_x, new_y, new_z = splev(new_t, tck)

    ax.scatter(x, y, z, color='blue')
    ax.plot(new_x, new_y, new_z, color=color)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.show()

    # spline_coord = np.zeros(num_coord, 3)
    # spline_coord[:, 0] = new_x
    # spline_coord[:, 1] = new_y
    # spline_coord[:, 2] = new_z
    # return spline_coord

#Exports atom coordinates as a csv file. Will save file to 
# current directory
#Params: coordinates = list, atom must coordinates be obtained from 
# a get_X_coordinates() function
#        csvfilename = str, name of new csv file
#@requires csvfilename must end in '.csv'     
def export_CSV(coordinates, csvfilename):
    coord_np = np.array(coordinates)
    df = pd.DataFrame(coord_np)
    df.to_csv(csvfilename, index=False)
    pass

#Finds the axis of a helix and returns a 1x3 vector 
# containing the direction of the axis
#Params: points = list, an nx3 list of coordinates that form a helix
#@requires points is an nx3 matrix
def helix_axis_pca(points):
    points_np = np.array(points)
    # Calculate the centroid of the points
    mean = np.mean(points_np, axis=0)

    # Center the points around the centroid
    centered_points = points_np - mean

    pca = PCA(n_components=3)
    pca.fit(centered_points)
    principle_axis = pca.components_[0]
    return principle_axis

#Returns a list of hydrogen bonds between atoms in a given chain for a helix
def get_hydrogen_bonds(structure, chain_id, start, end):
    residues = get_chain_residues(structure, chain_id)
    atoms = [atom for residue in residues if start <= residue.id[1] <= end for atom in residue]
    
    # Handle case where residue range contains no atoms (gap in chain)
    if not atoms:
        return []
    
    ns = NeighborSearch(atoms)
    hydrogen_bonds = []
    for atom in atoms:
        neighbors = ns.search(atom.coord, 3.5)  # Search within 3.5 Å
        for neighbor in neighbors:
            if neighbor.element in ['O', 'N']:
                hydrogen_bonds.append((atom, neighbor))
    return hydrogen_bonds

#Returns a list of hydrogen bonds between atoms in a given chain for a pleated sheet
def get_hydrogen_bonds_sheets(structure, chain_id, start, end):
    residues = get_chain_residues(structure, chain_id)
    atoms = [atom for residue in residues if start <= residue.id[1] <= end for atom in residue]
    
    # Handle case where residue range contains no atoms (gap in chain)
    if not atoms:
        return []
    
    ns = NeighborSearch(atoms)
    hydrogen_bonds = []
    for atom in atoms:
        if atom.element == 'O':
            neighbors = ns.search(atom.coord, 3.5)  # Search within 3.5 Å
            for neighbor in neighbors:
                if neighbor.element == 'N':
                    hydrogen_bonds.append((atom, neighbor))
    return hydrogen_bonds

#Calculates the beta sheet orientation from a list of hydrogen bonds
def calculate_beta_sheet_orientation(hydrogen_bonds):
    vectors = []
    for hbond in hydrogen_bonds:
        donor, acceptor = hbond
        vector = acceptor.coord - donor.coord
        vectors.append(vector)

    vectors = np.array(vectors)
    mean_vector = np.mean(vectors, axis=0)
    return mean_vector / np.linalg.norm(mean_vector)


def compute_sheet_reference_normals(structure, chain_id, sheet_residues):
    """
    Given a list of Cα coords for ALL residues in a sheet (across all strands),
    compute a single reference cross_strand direction for that sheet via PCA.
    sheet_residues: list of (start, end) tuples for each strand in this sheet
    Returns a unit vector for the cross_strand reference direction.
    """
    all_coords = []
    for (start, end) in sheet_residues:
        coords = get_CA_coords_for_range(structure, chain_id, start, end)
        all_coords.extend(coords)
    
    if len(all_coords) < 3:
        return np.array([0.0, 1.0, 0.0])
    
    points_np = np.array(all_coords)
    mean = np.mean(points_np, axis=0)
    centered = points_np - mean
    
    pca = PCA(n_components=3)
    pca.fit(centered)
    
    # Component 1 is the cross-strand direction for the whole sheet
    return pca.components_[1]

def beta_sheet_axes_pca(points):
    """
    Returns (strand_axis, cross_strand) for a beta sheet segment.
    strand_axis:  N->C direction (PCA component 0, sign-corrected)
    cross_strand: cross-strand width direction (PCA component 1)
    Both are unit vectors.
    """
    points_np = np.array(points)
    mean = np.mean(points_np, axis=0)
    centered = points_np - mean

    n_components = min(3, len(points_np), points_np.shape[1])
    pca = PCA(n_components=n_components)
    pca.fit(centered)

    strand_axis = pca.components_[0]
    nc_direction = points_np[-1] - points_np[0]
    if np.dot(strand_axis, nc_direction) < 0:
        strand_axis = -strand_axis

    if n_components >= 2:
        cross_strand = pca.components_[1]
    else:
        # fallback for degenerate case: pick any perpendicular
        perp = np.array([1, 0, 0])
        if abs(np.dot(strand_axis, perp)) > 0.9:
            perp = np.array([0, 1, 0])
        cross_strand = np.cross(strand_axis, perp)
        cross_strand /= np.linalg.norm(cross_strand)

    return strand_axis, cross_strand


def get_CA_coords_for_range(structure, chain_id, start_resnum, end_resnum):
    """
    Returns Cα coordinates for residues with sequence numbers in [start_resnum, end_resnum).
    Uses residue sequence number directly, avoiding shift arithmetic entirely.
    """
    residues = get_chain_residues(structure, chain_id)
    coords = []
    for residue in residues:
        resnum = residue.id[1]
        if start_resnum <= resnum < end_resnum:
            atoms = list(residue.get_atoms())
            # Find CA atom by name to be safe
            for atom in atoms:
                if atom.get_name() == 'CA':
                    coords.append(atom.get_coord())
                    break
    return coords

#Calculates the helix axis from a list of hydrogen bonds
def helix_axis_hbonds(hydrogen_bonds):
    if len(hydrogen_bonds) < 2:
        print("Not enough hydrogen bonds to calculate helix axis")
        return np.array([0, 0, 0])

    vectors = []
    for hbond in hydrogen_bonds:
        donor, acceptor = hbond
        vector = acceptor.coord - donor.coord
        vectors.append(vector)

    vectors = np.array(vectors)
    mean_vector = np.mean(vectors, axis=0)
    return mean_vector / np.linalg.norm(mean_vector)