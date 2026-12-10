from proteinlib import *
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev, make_smoothing_spline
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

def find_secondary_structure(secondary_structure, dssp_code):
    indices = []
    start_index = None

    for i, char in enumerate(secondary_structure):
        if char == dssp_code:
            if start_index == None:
                start_index = i
            if i == (len(secondary_structure)-1):
                indices.append((start_index, i))
        else:
            if start_index != None:
                indices.append((start_index, i))
                start_index = None   

    return indices

def get_link_indices(dssp):
    indices = []
    for chain in dssp:
        secondary_structure = chain['secondary_structure']
        start_index = None
        link_length = 0
        link_start = None
        chain_indices = []
        for i, char in enumerate(secondary_structure):
            if char == 'c':
                if start_index == None:
                    if i == 0:
                        start_index = i
                        link_start = 0
                    elif i == 1:
                        start_index = i-1
                        link_start = 1
                    else:
                        start_index = i-2
                        link_start = 2
                link_length += 1
                if i == (len(secondary_structure)-1):
                    chain_indices.append((start_index, i, link_start, link_length))
            else:
                if start_index != None:
                    if i == (len(secondary_structure)-1):
                        chain_indices.append((start_index, i, link_start, link_length))
                    elif i == (len(secondary_structure)-2):
                        chain_indices.append((start_index, i+1, link_start, link_length))
                    else:
                        chain_indices.append((start_index, i+2, link_start, link_length))
                    start_index = None
                    link_start = None
                    link_length = 0
        indices.append(chain_indices)
    return indices

def get_structure_indices(dssp, dssp_code):
    indices = []
    for chain in dssp:
        secondary_structure = chain['secondary_structure']
        chain_indices = find_secondary_structure(secondary_structure, dssp_code)
        indices.append(chain_indices)
    return indices

def get_residue_nums(dssp, secondary_structure_indices, link=False):
    residue_nums = []
    for i in range(len(secondary_structure_indices)):
        chain = secondary_structure_indices[i]
        residue_numbers = dssp[i]['residue_numbers']
        chain_tuples = []
        for residue_tuple in chain:
            if link:
                seq_tuple = (residue_numbers[residue_tuple[0]], residue_numbers[residue_tuple[1]], residue_tuple[2], residue_tuple[3])
            else:
                seq_tuple = (residue_numbers[residue_tuple[0]], residue_numbers[residue_tuple[1]])
            chain_tuples.append(seq_tuple)
        residue_nums.append(chain_tuples)
    return residue_nums

#residue_nums must be 2d array containing tuples of len = 2
def get_sequences(structure, residue_nums, first_res_num = 1):
    sequence = []
    assert(num_chains(structure) <= len(residue_nums))
    for i in range(num_chains(structure)):
        chain = residue_nums[i]
        residues = get_chain_residues(structure, i)
        for seq_tuple in chain:
            start, end = seq_tuple
            residue_seq = get_sequence_from_residues(start, end, residues, first_res_num)
            sequence.append(residue_seq)
    return sequence

def get_link_sequences(structure, residue_nums, first_res_num=1):
    sequences = []
    assert(num_chains(structure) <= len(residue_nums))
    for i in range(num_chains(structure)):
        chain = residue_nums[i]
        residues = get_chain_residues(structure, i)
        for seq_tuple in chain:
            start, end = seq_tuple[0], seq_tuple[1]
            link_start, link_length = seq_tuple[2], seq_tuple[3]
            residue_seq = [link_start, link_length]
            residue_seq.extend(get_sequence_from_residues(start, end, residues, first_res_num))
            sequences.append(residue_seq)
    return sequences

def get_link_coordinates(sequences):
    coordinates = []
    for sequence in sequences:
        sequence_coord = [(sequence[0], 0, 0), (sequence[1], 0, 0)]
        sequence_coord.extend(get_CA_coordinates(sequence[2:]))
        coordinates.append(sequence_coord)
    return coordinates

def get_sequence_coordinates(sequences, helix=False):
    coordinates = []
    if helix:
        for sequence in sequences:
            sequence_coord = get_CA_coordinates(sequence)
            axis = helix_axis(sequence_coord)
            seq_axis = [axis]
            seq_axis.extend(sequence_coord)
            coordinates.append(seq_axis)
    else:
        for sequence in sequences:
            sequence_coord = get_CA_coordinates(sequence)
            coordinates.append(sequence_coord)
    return coordinates
    
def plot_structure(coordinates, ax, color, smooth = False, link=False, helix=False):
    for i in range(4):
        coordinate_seq = coordinates[i]
        if link:
            atoms_np = np.array(coordinate_seq[2:])
        elif helix:
            atoms_np = np.array(coordinate_seq[1:])
        else:
            atoms_np = np.array(coordinate_seq)

        x = atoms_np[:, 0]
        y = atoms_np[:, 1]
        z = atoms_np[:, 2]

        num_coords = atoms_np.shape[0]
        if num_coords == 0:
            continue
        elif num_coords == 1:
            ax.plot(x, y, z, color = "pink")
            continue
        elif num_coords == 2:
            if smooth:
                tck, u = splprep([x, y, z], s=10**9, k=1)
            else:
                tck, u = splprep([x, y, z], s=0, k=1)
        elif num_coords == 3:
            if smooth:
                tck, u = splprep([x, y, z], s=10**9, k=2)
            else:
                tck, u = splprep([x, y, z], s=0, k=2)
        else:
            if smooth:
                tck, u = splprep([x, y, z], s=10**9)
            else:
                tck, u = splprep([x, y, z], s=0)
        new_t = np.linspace(0, 1, 100)
        new_x, new_y, new_z = splev(new_t, tck)
        if smooth:
            new_sheet_coordinates = [[0.0, 0.0, 0.0] for i in range(100)]
            new_sheet_coordinates = np.array(new_sheet_coordinates)
            new_sheet_coordinates[:,0] = new_x
            new_sheet_coordinates[:,1] = new_y
            new_sheet_coordinates[:,2] = new_z
            coordinates[i] = new_sheet_coordinates
            print(new_sheet_coordinates)
        ax.plot(new_x, new_y, new_z, color=color)
    if smooth:
        return coordinates

def find_first_resnum(structure, dssp):
    all_res_nums = []
    for i in range(num_chains(structure)):
        chain = dssp[i]['residue_numbers']
        all_res_nums.extend(chain)
    return(min(all_res_nums))

def append_to_csv(full_array, coordinates):
    full_array.append((len(coordinates), 0, 0))
    for coord_seq in coordinates:
        full_array.append((len(coord_seq), 0, 0))
        full_array.extend(coord_seq)
    return full_array

def  main():
    path = 'proteins/1a3n.cif'
    code_id = '1a3n'

    with open('1A3N_icn3d_ss.txt') as f: 
        data = f.read() 
    
    dssp_js = json.loads(data)
    dssp = process_data(dssp_js)

    structure = get_chain_structure_mmcif(path, code_id)

    first_resnum = find_first_resnum(structure, dssp)

    #Find coordinates of all helices
    print("finding helices...")
    helix_indices = get_structure_indices(dssp, 'H')
    helix_residue_nums = get_residue_nums(dssp, helix_indices)
    helix_sequences = get_sequences(structure, helix_residue_nums, first_resnum)
    helix_coordinates = get_sequence_coordinates(helix_sequences, helix=True)
    
    #Find coordinates of all sheets
    print("finding sheets...")
    sheet_indices = get_structure_indices(dssp, 'E')
    sheet_residue_nums = get_residue_nums(dssp, sheet_indices)
    sheet_sequences = get_sequences(structure, sheet_residue_nums, first_resnum)
    sheet_coordinates = get_sequence_coordinates(sheet_sequences)

    #Find coordinates of all links
    print("finding links...")
    link_indices = get_link_indices(dssp)
    link_residue_nums = get_residue_nums(dssp, link_indices, link=True)
    link_sequences = get_link_sequences(structure, link_residue_nums, first_resnum)
    link_coordinates = get_link_coordinates(link_sequences)

    #plot everything
    fig = plt.figure()
    ax = fig.add_subplot(111, projection = '3d')
    
    plot_structure(helix_coordinates, ax, "red", helix=True)
    print("plotted all helices!!!")

    # new_sheet_coordinates = plot_structure(sheet_coordinates, ax, "green", smooth = True)
    # print("plotted all sheets!!!")

    plot_structure(link_coordinates, ax, "blue", link=True)
    print("plotted all links!!!")

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.show()

    full_array = []
    full_array = append_to_csv(full_array, helix_coordinates)
    full_array = append_to_csv(full_array, new_sheet_coordinates)
    full_array = append_to_csv(full_array, link_coordinates)
    full_array_np = np.array(full_array)
    df = pd.DataFrame(full_array_np)
    # df.to_csv('4rmb_sheets.csv', index=False)


main()


