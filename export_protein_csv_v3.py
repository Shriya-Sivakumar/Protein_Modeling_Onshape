from proteinlib import *
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import splprep, splev, make_smoothing_spline, CubicSpline
import pandas as pd
import os
import re

def get_coordinates(structure, chain_id, start_index, end_index, init = False, shift = 1):
    residues = get_chain_residues(structure, chain_id)

    if init:
        start = get_sequence_from_residues(start_index, start_index+1, residues, shift)
        coordinates = get_backbone_coordinates(start)
        sequence = get_sequence_from_residues(start_index+1, end_index, residues, shift)
        coordinates.extend(get_CA_coordinates(sequence))
    else:
        sequence = get_sequence_from_residues(start_index, end_index, residues, shift)
        coordinates = get_CA_coordinates(sequence)

    return coordinates


def export_csv(structure, secondary_structure, file_name):
    #start with num of chains
    coordinates = [(len(secondary_structure), 0, 0)]

    #interate through each chain
    for i, chain in enumerate(secondary_structure):
        chain_start_index = len(coordinates)
        ss = chain['secondary_structure']
        start_index = chain['start_index']
        end_index = chain['end_index']
        num_structures = 0

        curr_structure = None
        init = False
        start = 0
        #iterate through each character in secondary structure summary
        for j, c in enumerate(ss, start_index):

            if (c == ' ' or c == 'T' or c == 'C'):

                if j == start_index:
                    init = True
                    curr_structure = 1
                    start = j
                    #starts with link (code 1)
                    coordinates.append((1, 0, 0))
                elif curr_structure != 1:
                    #beginning of new link
                    curr_structure = 1
                    coords = get_coordinates(structure, i, start, j, init, start_index)
                    init = False
                    
                    start = j-1
                    #append num coordinates of prev structure
                    coordinates.append((len(coords), 0, 0))
                    #extend with coordinates of prev structure
                    coordinates.extend(coords)
                    num_structures += 1
                    #curr structure is a link (code 1)
                    coordinates.append((1, 0, 0))
            
            elif c == 'H':
                
                if j == start_index:
                    init = True
                    curr_structure = 2
                    start = j
                    #starts with alpha helix (code 2)
                    coordinates.append(((2, 0, 0)))

                elif curr_structure != 2:
                    #beginning of new alpha helix
                    if curr_structure == 1 or curr_structure == 3:
                        coords = get_coordinates(structure, i, start, j+1, init, start_index)
                    else:
                        coords = get_coordinates(structure, i, start, j, init, start_index)
                    init = False
                    curr_structure = 2

                    start = j
                    #append num coordinates of prev structure
                    coordinates.append((len(coords), 0, 0))
                    #extend with coordinates of prev structure
                    coordinates.extend(coords)
                    num_structures += 1
                    #curr structure is an alpha helix (code 2)
                    coordinates.append((2, 0, 0))
                
            elif c == 'G':
                
                if j == start_index:
                    init = True
                    curr_structure = 3
                    start = j
                    #starts with 3-10 helix (code 3)
                    coordinates.append(((3, 0, 0)))
                
                elif curr_structure != 3:
                    #beginning of new 3-10 helix
                    if curr_structure == 1:
                        coords = get_coordinates(structure, i, start, j+1, init, start_index)
                    else:
                        coords = get_coordinates(structure, i, start, j, init, start_index)
                    init = False
                    curr_structure = 3

                    start = j-1
                    #append num coordinates of prev structure
                    coordinates.append((len(coords), 0, 0))
                    #extend with coordinates of prev structure
                    coordinates.extend(coords)
                    num_structures += 1
                    #curr structure is 3-10 helix (code 3)
                    coordinates.append((3, 0, 0))
            
            elif c == 'I':

                if j == start_index:
                    init = True
                    curr_structure = 4
                    start = j
                    #starts with pi helix (code 4)
                    coordinates.append(((4, 0, 0)))
                
                elif curr_structure != 4:
                    #beginning of new pi helix
                    if curr_structure == 1 or curr_structure == 3:
                        coords = get_coordinates(structure, i, start, j+1, init, start_index)
                    else:
                        coords = get_coordinates(structure, i, start, j, init, start_index)
                    init = False
                    curr_structure = 4

                    start = j
                    #append num coordinates of prev structure
                    coordinates.append((len(coords), 0, 0))
                    #extend with coordinates of prev structure
                    coordinates.extend(coords)
                    num_structures += 1
                    #curr structure is pi helix (code 4)
                    coordinates.append((4, 0, 0))
            
            elif c == 'E':

                if j == start_index:
                    init = True
                    curr_structure = 5
                    start = j
                    #starts with beta sheet (code 5)
                    coordinates.append(((5, 0, 0)))

                elif curr_structure != 5:
                    #beginning of beta sheet helix
                    if curr_structure == 1 or curr_structure == 3:
                        coords = get_coordinates(structure, i, start, j+1, init, start_index)
                    else:
                        coords = get_coordinates(structure, i, start, j, init, start_index)
                    init = False
                    curr_structure = 5

                    start = j
                    #append num coordinates of prev structure
                    coordinates.append((len(coords), 0, 0))
                    #extend with coordinates of prev structure
                    coordinates.extend(coords)
                    num_structures += 1
                    #curr structure is beta sheet (code 5)
                    coordinates.append((5, 0, 0))
            
            #add code for isolated beta bridges 'B' and 'b' with code 6 (and 7 if necessary)

            if j == end_index:
                coords = get_coordinates(structure, i, start, j, init, start_index)
                init = False

                #append num coordinates of prev structure
                coordinates.append((len(coords), 0, 0))
                #extend with coordinates of prev structure
                coordinates.extend(coords)
                num_structures += 1
            
        #insert number of structures to top of list
        coordinates.insert(chain_start_index, (num_structures, 0, 0))

    coordinates_np = np.array(coordinates)
    df = pd.DataFrame(coordinates_np)
    df.to_csv(file_name, index=False)

    return coordinates                

def parse_stride(data):
    """
    Parses STRIDE output data and extracts the secondary structure summary for each chain.

    Args:
        data: The STRIDE output data as a string.

    Returns:
        A list of dictionaries, one for each chain, containing:
            - chain_id: The chain ID.
            - sequence: The amino acid sequence of the chain.
            - secondary_structure: The secondary structure assignment 
                                    (H for helix, G for helix, T for turn, 
                                     C for coil).
    """

    secondary_structure_summary = []
    current_chain = None
    current_sequence = ""
    current_structure = ""
    start_index = 0
    end_index = 0

    i = 0
    for line in data.splitlines():
        if line.startswith("CHN"):
            if current_chain and current_sequence and current_structure:
                secondary_structure_summary.append({
                    "chain_id": current_chain,
                    "sequence": current_sequence,
                    "secondary_structure": current_structure,
                    "start_index" : start_index,
                    "end_index" : end_index,
                })
                current_sequence = ""
                current_structure = ""
                start_index = 0
                end_index = 0
                i=0
            current_chain = line.split()[2]
        elif line.startswith("SEQ"):
            curr_line = line.split()
            current_sequence += curr_line[2]
            if i == 0:
                start_index = int(curr_line[1])
                end_index = int(curr_line[3])
            else:
                end_index = int(curr_line[3])
            i += 1
        elif line.startswith("STR"):
            current_structure += line.strip()[10:60]

    if current_chain and current_sequence and current_structure:
        secondary_structure_summary.append({
            "chain_id": current_chain,
            "sequence": current_sequence,
            "secondary_structure": current_structure,
            "start_index" : start_index,
            "end_index" : end_index,
        })

    return secondary_structure_summary

# def find_helix_axis(structure, chain_id, start, end):
#     points = get_coordinates(structure, chain_id, start, end)
#     points = np.vstack(points)
#     # print(points)
#     if len(points) < 3:
#         print(f"Not enough points to calculate helix axis for chain {chain_id}, start {start}, end {end}")
#         return np.array([0, 0, 0])
#     # if len(points) == 3:
#     #     trace_spline_3d(points, 'red', 2)
#     # else:
#     #     trace_spline_3d(points, 'red', 3)
#     return helix_axis_pca(points)

def find_helix_axis(structure, chain_id, start, end):
    hydrogen_bonds = get_hydrogen_bonds(structure, chain_id, start, end)
    helix_axis = helix_axis_hbonds(hydrogen_bonds)
    return helix_axis

def append_sequence(curr_structure, start, end, structure, chain_id, original_end=None, sheet_reference=None):
    """
    Append a secondary structure segment.
    
    Args:
        curr_structure: Type of structure (1-5)
        start: Start residue index
        end: End residue index (may include absorbed residues)
        structure: Structure object
        chain_id: Chain identifier
        original_end: Original end before absorption (used for helix axis calculation)
    """
    if original_end is None:
        original_end = end
        
    if curr_structure == 1:
        #link
        return [(1, start, end)]
    if curr_structure == 2:
        #alpha helix
        ss = [(2, start, end)]
        ss.append(find_helix_axis(structure, chain_id, start, original_end))
        return ss
    if curr_structure == 3:
        #3-10 helix
        ss = [(3, start, end)]
        ss.append(find_helix_axis(structure, chain_id, start, original_end))
        return ss
    if curr_structure == 4:
        #pi helix
        ss = [(4, start, end)]
        if original_end-start+1 < 3:
            print(f"Pi helix too short to calculate axis: Chain {chain_id}, Start {start}, End {original_end}")
            return ss
        ss.append(find_helix_axis(structure, chain_id, start, original_end))
        return ss
    if curr_structure == 5:
        coords = get_CA_coords_for_range(structure, chain_id, start, end)
        if len(coords) < 2:
            return [(5, start, end), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]
        strand_axis, cross_strand = beta_sheet_axes_pca(coords)
        
        # Align cross_strand to sheet reference if available
        if sheet_reference is not None:
            if np.dot(cross_strand, sheet_reference) < 0:
                cross_strand = -cross_strand
        
        return [(5, start, end), tuple(strand_axis), tuple(cross_strand)]


# #previous get secondary structure function
# def get_secondary_structure(secondary_structure, structure, chain, start_index, end_index):
#     coordinates = []
#     # ss = secondary_structure[chain]['secondary_structure']
#     ss = secondary_structure
#     # start_index = secondary_structure[chain]['start_index']
#     # end_index = secondary_structure[chain]['end_index']

#     curr_structure = None
#     init = False
#     start = start_index
#     num_structures = 0
#     for i, c in enumerate(ss, start_index):
#         if (c == 'c'):
#             if i == start_index:
#                 curr_structure = 1
#             elif curr_structure != 1:
#                 coordinates.extend(append_sequence(curr_structure, start, i, structure, chain))
#                 curr_structure = 1
#                 num_structures+=1
#                 start = i
#         elif (c == 'H'):
#             if i == start_index:
#                 curr_structure = 2
#             elif curr_structure != 2:
#                 coordinates.extend(append_sequence(curr_structure, start, i, structure, chain))
#                 curr_structure = 2
#                 num_structures+=1
#                 start = i
#         elif (c == 'G'):
#             if i == start_index:
#                 curr_structure = 3
#             elif curr_structure!= 3:
#                 coordinates.extend(append_sequence(curr_structure, start, i, structure, chain))
#                 curr_structure = 3
#                 num_structures+=1
#                 start = i
#         elif (c == 'I'):
#             if i == start_index:
#                 curr_structure = 4
#             elif curr_structure not in [2, 3, 4]:
#                 coordinates.extend(append_sequence(curr_structure, start, i, structure, chain))
#                 curr_structure = 4
#                 num_structures+=1
#                 start = i
#         elif (c == 'E'):
#             if i == start_index:
#                 curr_structure = 5
#             elif curr_structure!= 5:
#                 coordinates.extend(append_sequence(curr_structure, start, i, structure, chain))
#                 curr_structure = 5
#                 num_structures+=1
#                 start = i
#         if i == end_index:
#             coordinates.extend(append_sequence(curr_structure, start, i+1, structure, chain))
#             num_structures+=1
#     return coordinates, num_structures


def get_secondary_structure(secondary_structure, structure, chain, 
                             start_index, end_index, sheet_ids=None):
    
    # Precompute one reference cross_strand per sheet ID
    sheet_references = {}
    if sheet_ids:
        # Group strand ranges by sheet ID
        sheet_strand_ranges = {}
        curr = None
        seg_start = start_index
        for i, c in enumerate(secondary_structure, start_index):
            if c == 'E':
                resnum = i
                sid = sheet_ids.get(resnum)
                if curr != 'E':
                    seg_start = resnum
                curr = 'E'
            else:
                if curr == 'E':
                    # end of a strand
                    sid = sheet_ids.get(seg_start)
                    if sid:
                        if sid not in sheet_strand_ranges:
                            sheet_strand_ranges[sid] = []
                        sheet_strand_ranges[sid].append((seg_start, i))
                curr = c
        
        for sid, ranges in sheet_strand_ranges.items():
            all_coords = []
            for (s, e) in ranges:
                all_coords.extend(get_CA_coords_for_range(structure, chain, s, e))
            if len(all_coords) >= 3:
                pts = np.array(all_coords)
                centered = pts - np.mean(pts, axis=0)
                n = min(3, len(pts), centered.shape[1])
                pca = PCA(n_components=n)
                pca.fit(centered)
                sheet_references[sid] = pca.components_[1] if n >= 2 else np.array([0,1,0])
    
    # Now run the main loop, passing sheet_reference to append_sequence
    coordinates = []
    curr_structure = None
    start = start_index
    num_structures = 0
    
    for i, c in enumerate(secondary_structure, start_index):
        stype = {'c':1,'H':2,'G':3,'I':4,'E':5}.get(c)
        if stype is None:
            continue
        if curr_structure is None:
            curr_structure = stype
            start = i
        elif curr_structure != stype:
            ref = None
            if curr_structure == 5 and sheet_ids:
                sid = sheet_ids.get(start)
                ref = sheet_references.get(sid)
            coordinates.extend(append_sequence(curr_structure, start, i, 
                                               structure, chain, 
                                               sheet_reference=ref))
            num_structures += 1
            curr_structure = stype
            start = i
        if i == end_index:
            ref = None
            if curr_structure == 5 and sheet_ids:
                sid = sheet_ids.get(start)
                ref = sheet_references.get(sid)
            coordinates.extend(append_sequence(curr_structure, start, i+1,
                                               structure, chain,
                                               sheet_reference=ref))
            num_structures += 1
    
    return coordinates, num_structures


def extract_secondary_structure(txt_file):
    secondary_structure = {}
    chain_indices = {}
    sheet_ids = {}  # NEW: {chain: {resnum: sheet_id}}
    
    with open(txt_file, 'r') as file:
        for line in file:
            match = re.match(r'(\w+)\s*/(\w):(\d+)\s+(\S?)\s*(.*)', line.strip())
            if match:
                residue, chain, residue_number, structure, rest = match.groups()
                residue_number = int(residue_number)
                if not structure or structure in ['>', '<', '3', '4', '5', 'X']:
                    structure = 'c'
                if chain not in secondary_structure:
                    secondary_structure[chain] = []
                    chain_indices[chain] = [residue_number, residue_number]
                    sheet_ids[chain] = {}
                secondary_structure[chain].append(structure)
                chain_indices[chain][1] = residue_number
                
                # Parse sheet ID from rest column if this is a beta strand
                if structure == 'E':
                    parts = rest.split()
                    # parts[0] is sheet_id (e.g. 'A'), parts[1] is strand label if present
                    if len(parts) >= 1:
                        sheet_ids[chain][residue_number] = parts[0]
            else:
                match = re.match(r'(\w+)\s*/(\w):(\d+)', line.strip())
                if match:
                    residue, chain, residue_number = match.groups()
                    residue_number = int(residue_number)
                    structure = 'c'
                    if chain not in secondary_structure:
                        secondary_structure[chain] = []
                        chain_indices[chain] = [residue_number, residue_number]
                        sheet_ids[chain] = {}
                    secondary_structure[chain].append(structure)
                    chain_indices[chain][1] = residue_number
    
    return secondary_structure, chain_indices, sheet_ids

def main(code_id, chain_filter=None):

    path_cif = f'proteins/{code_id}.cif'
    path_dssp = f'proteins/{code_id}_chimera_dssp.txt'

    structure = get_chain_structure_mmcif(path_cif, code_id)

    print("Current working directory:", os.getcwd())

    txt_file = os.path.join(os.getcwd(), path_dssp)
    print(f"Constructed TXT file path: {txt_file}")

    if not os.path.exists(txt_file):
        print(f"TXT file does not exist: {txt_file}")
        return

    ss, chain_indices, ss_sheet_ids = extract_secondary_structure(txt_file)
    
    # Get all chain IDs in order for indexing
    all_chain_ids = list(ss.keys())
    
    # Filter for specific chain if requested
    if chain_filter:
        ss = {k: v for k, v in ss.items() if k == chain_filter}
        chain_indices = {k: v for k, v in chain_indices.items() if k == chain_filter}

    coordinates = [(len(ss), 0, 0)]
    # coordinates = [(1, 0, 0)]
    
    for chain, structures in ss.items():
        # Get the original chain index
        chain_index = all_chain_ids.index(chain)
        start_index, end_index = chain_indices[chain]
        # print(chain_indices[chain])
        chain_coords = get_coordinates(structure, chain_index, start_index, end_index, init = True, shift = start_index)
        # print(chain_coords)
        num_coords = len(chain_coords)
        # print(num_coords)
        coordinates.append((num_coords, 0, 0))
        chain_sheet_ids = ss_sheet_ids.get(chain, {})
        secondary_structure, num_structures = get_secondary_structure(structures, structure, chain_index, 
                                                                      start_index, end_index, sheet_ids = chain_sheet_ids)
        coordinates.append((num_structures, 0, 0))
        coordinates.extend(chain_coords)
        coordinates.extend(secondary_structure)

    coordinates_np = np.array(coordinates)
    df = pd.DataFrame(coordinates_np)

    # if len(ss) > 1:
    #     print("Chain 1 secondary_structure output:")
    #     secondary_structure_debug, _ = get_secondary_structure(
    #         list(ss.values())[1], structure, 1, 
    #         list(chain_indices.values())[1][0],
    #         list(chain_indices.values())[1][1]
    #     )
        # for item in secondary_structure_debug:
        #     print(item)

    if chain_filter:
        filename = f'test_csvs/{code_id}_v4_chain{chain_filter}.csv'
    else:
        filename = f'CSVs/{code_id}_v4.csv'
    
    df.to_csv(filename, index=False)

    

    # # Access extracted information
    # for chain_data in ss:
    #     print(f"Chain: {chain_data['chain_id']}")
    #     print(f"Sequence:  {chain_data['sequence']}")
    #     print(f"Structure: {chain_data['secondary_structure']}")
    #     print(f"Start Index: {chain_data['start_index']}")
    #     print(f"End Index: {chain_data['end_index']}")
    #     print()

    # coordinates = []
    # for i in range(len(ss)):
    #     chain = ss[i]
    #     coordinates.append(get_coordinates(structure, i, chain['start_index'], chain['end_index']))

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')

    # colors = ["red", "blue", "green", "black"]

    # for i in range(len(coordinates)):
    #     coords = coordinates[i]
    #     trace_spline_3d(coords, colors[i], 3, ax)
    
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    # ax.set_zlabel('Z')

    # plt.show()

    # export_csv(structure, ss, '1a3n_v3.csv')

main(code_id = '9bht')