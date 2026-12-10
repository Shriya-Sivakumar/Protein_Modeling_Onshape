from proteinlib import *
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev, make_smoothing_spline, CubicSpline
import pandas as pd

def process_data(data):
    results = []

    for chain_data in data["data"]:
        chain_id = chain_data["chain"]
        residue_numbers = [int(num) for num in chain_data["resi"].split(",")]
        residue_names = chain_data["resn"]
        secondary_structure = chain_data["secondary"]

        # Check if the number of residues matches the expected length
        if len(residue_numbers) != len(residue_names) or len(residue_numbers) != len(secondary_structure):
            print(f"Error: Mismatched lengths for chain {chain_id}")
            continue

        if "Misc" in chain_id:
            continue

        # Extract HEM residues and their positions
        hem_residues = []
        for i, (residue_number, residue_name, secondary_structure_code) in enumerate(zip(residue_numbers, residue_names, secondary_structure)):
            if residue_name == "HEM":
                hem_residues.append((residue_number, secondary_structure_code))

        # Create a dictionary with extracted information
        result = {
            "chain_id": chain_id,
            "residue_numbers": residue_numbers,
            "secondary_structure": secondary_structure,
            "hem_residues": hem_residues
        }

        results.append(result)

    return results
    
def separate_ss(dssp):
    indices = []
    start_index = None
    curr_structure = None
    for chain in dssp:
        ss = chain['secondary_structure']
        chain_indices = []
        # print(ss)
        for i, char in enumerate(ss):
            # print(i, char, start_index)
            if char == 'c':
                if start_index == None:
                    if i == 0:
                        start_index = i
                    else:
                        start_index = i-1
                    curr_structure = "c"
                elif curr_structure != "c":
                    chain_indices.append((curr_structure, start_index, i))
                    start_index = i-1
                    curr_structure = 'c'
            elif char == 'H':
                if start_index == None:
                    start_index = i
                    curr_structure = 'H'
                elif curr_structure != 'H':
                    if curr_structure == 'c':
                        if i == len(ss)-1:
                            chain_indices.append((curr_structure, start_index, i))
                        else:
                            chain_indices.append((curr_structure, start_index, i+1))
                    else:    
                        chain_indices.append((curr_structure, start_index, i))
                    start_index = i
                    curr_structure = 'H'
            elif char == 'E':
                if start_index == None:
                    start_index = i
                    curr_structure = 'E'
                elif curr_structure != 'E':
                    if curr_structure == 'c':
                        if i == len(ss)-1:
                            chain_indices.append((curr_structure, start_index, i))
                        else:
                            chain_indices.append((curr_structure, start_index, i+1))
                    else:    
                        chain_indices.append((curr_structure, start_index, i))
                    start_index = i
                    curr_structure = 'E'
            if i == len(ss)-1:
                assert(start_index!=None)
                chain_indices.append((curr_structure, start_index, i))
        indices.append(chain_indices)
        start_index = None
        curr_structure = None
    return indices    

def find_first_resnum(structure, dssp):
    all_res_nums = []
    for i in range(num_chains(structure)):
        chain = dssp[i]['residue_numbers']
        all_res_nums.extend(chain)
    return(min(all_res_nums))

def get_residue_nums(dssp, ss_indices):
    residue_nums = []
    for i in range(len(ss_indices)):
        chain = ss_indices[i]
        residue_numbers = dssp[i]['residue_numbers']
        chain_tuples = []
        for residue_tuple in chain:
            seq_tuple = (residue_tuple[0], residue_numbers[residue_tuple[1]], residue_numbers[residue_tuple[2]])
            chain_tuples.append(seq_tuple)
        residue_nums.append(chain_tuples)
    return residue_nums

def get_sequences(structure, residue_nums, first_res_num = 1):
    sequence = []
    assert(num_chains(structure) <= len(residue_nums))
    for i in range(num_chains(structure)):
        chain = residue_nums[i]
        residues = get_chain_residues(structure, i)
        chain_seqs = []
        for seq_tuple in chain:
            ss, start, end = seq_tuple
            residue_seq = get_sequence_from_residues(start, end, residues, first_res_num)
            residue_seq.insert(0, ss)
            chain_seqs.append(residue_seq)
        sequence.append(chain_seqs)
    return sequence

# def get_sequence_coordinates(sequences):
#     coordinates = []
#     if helix:
#         for sequence in sequences:
#             sequence_coord = get_CA_coordinates(sequence)
#             axis = helix_axis(sequence_coord)
#             seq_axis = [axis]
#             seq_axis.extend(sequence_coord)
#             coordinates.append(seq_axis)
#     else:
#         for sequence in sequences:
#             sequence_coord = get_CA_coordinates(sequence)
#             coordinates.append(sequence_coord)
#     return coordinates

def smooth_spline(coordinates):
    atoms_np = np.array(coordinates)
    num_coords = atoms_np.shape[0]
    x = atoms_np[:, 0]
    y = atoms_np[:, 1]
    z = atoms_np[:, 2]
    if num_coords == 2:
        tck, u = splprep([x, y, z], s=10**9, k=1)
    elif num_coords == 3:
        tck, u = splprep([x, y, z], s=10**9, k=2)
    else:
        tck, u = splprep([x, y, z], s=10**9)
    new_t = np.linspace(0, 1, 100)
    new_x, new_y, new_z = splev(new_t, tck)
    new_sheet_coordinates = [[0.0, 0.0, 0.0] for i in range(100)]
    new_sheet_coordinates = np.array(new_sheet_coordinates)
    new_sheet_coordinates[:,0] = new_x
    new_sheet_coordinates[:,1] = new_y
    new_sheet_coordinates[:,2] = new_z

    start_deriv = splev(0, tck, der=1)
    end_deriv = splev(u[num_coords-1], tck, der=1)
    return new_sheet_coordinates, start_deriv, end_deriv

def eval_link_derivative(coords):
    coords_np = np.array(coords)
    x = coords_np[:, 0]
    y = coords_np[:, 1]
    z = coords_np[:, 2]
    num_coords = coords_np.shape[0]
    if num_coords == 3:
        tck, u = splprep([x, y, z], s=0, k=1)
    else:
        tck, u = splprep([x, y, z], s=0, k=2)
    deriv = []
    for i in range(1, num_coords-1):
        deriv.append(tuple(splev(u[i+1], tck, der=1)))
    return deriv

def eval_end_spline_derivative(coords):
    coords_np = np.array(coords)
    x = coords_np[:,0]
    y = coords_np[:,1]
    z = coords_np[:,2]
    num_coords = coords_np.shape[0]
    
    if num_coords == 2:
        tck, u = splprep([x, y, z], s=0, k=1)
    elif num_coords == 3:
        tck, u = splprep([x, y, z], s=0, k=2)
    elif num_coords > 3:
        tck, u = splprep([x, y, z], s=0, k=3)
    start_deriv = splev(0, tck, der=1)
    end_deriv = splev(u[num_coords-1], tck, der=1)
    return start_deriv, end_deriv

def get_sequence_coordinates(sequences):
    coordinates = []
    end_deriv = None
    num_sequences = 0
    for chain in sequences:
        for seq in chain:
            num_sequences += 1
    coordinates.append((num_sequences, 0, 0))
    for chain in sequences:
        for i, seq in enumerate(chain):
            ss = seq[0]
            if ss == 'c':
                coordinates.append((1, 0, 0))
                if end_deriv != None:
                    coordinates.append(tuple(end_deriv))
                    end_deriv = None
                else:
                    coordinates.append((0, 0, 0))
                coords = get_CA_coordinates(seq[1:])
                coordinates.append((len(coords), 0, 0))
                coordinates.extend(coords)
                deriv = eval_link_derivative(coords)
                print(deriv)
                print("")
                coordinates.append((len(deriv), 0, 0))
                coordinates.extend(deriv)
                if (i == (len(chain)-1)):
                    coordinates.append((0, 0, 0))
            elif ss == 'H':
                coords = get_CA_coordinates(seq[1:])
                start_deriv, end_deriv = eval_end_spline_derivative(coords)
                coordinates.append(tuple(start_deriv))
                coordinates.append((2, 0, 0))
                coordinates.append(helix_axis(coords))
                coordinates.append((len(coords), 0, 0))
                coordinates.extend(coords)
            elif ss == 'E':
                coords = get_CA_coordinates(seq[1:])
                spline_coords, start_deriv, end_deriv = smooth_spline(coords)
                coordinates.append(tuple(start_deriv))
                coordinates.append((3, 0, 0))
                coordinates.append((spline_coords.shape[0], 0, 0))
                coordinates.extend(spline_coords.tolist())
    return coordinates

def main():
    path = 'proteins/1a3n.cif'
    code_id = '1a3n'

    with open('1A3N_icn3d_ss.txt') as f: 
        data = f.read() 
    
    dssp_js = json.loads(data)
    dssp = process_data(dssp_js)

    structure = get_chain_structure_mmcif(path, code_id)
    first_resnum = find_first_resnum(structure, dssp)

    ss_indices = separate_ss(dssp)
    residue_nums = get_residue_nums(dssp, ss_indices)
    sequences = get_sequences(structure, residue_nums, first_resnum)

    coordinates = get_sequence_coordinates(sequences)
    coordinates_np = np.array(coordinates)
    df = pd.DataFrame(coordinates_np)
    df.to_csv('1a3n_v2.csv', index=False)

main()
