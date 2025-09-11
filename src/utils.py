from trimesh import Trimesh
from typing import List, Callable
import numpy as np
import scipy
import trimesh
from scipy import linalg

import random
import copy

from scipy.sparse import csr_matrix


def get_adj_mat(graph_adj_lists, weight_list):
    # Auxiliary functions for the brute-force integrator.
    N = len(graph_adj_lists)
    row_indices = []
    col_indices = []
    data = []

    for i in range(N):
        for j_index, j in enumerate(graph_adj_lists[i]):
            row_indices.append(i)
            col_indices.append(j)
            data.append(weight_list[i][j_index])

    csr_adjacency = csr_matrix((data, (row_indices, col_indices)), shape=(N, N))
    return csr_adjacency


def generate_weights_from_adjacency_list(
    adjacency_lists: List[List[int]], positions: np.ndarray = None, unweighted=False
) -> List[List[int]]:
    """
    given an adjacency list, this function will return the corresponding unweighted list
    (every element equal to 1 in this unweighted list)
    """
    weight_lists = []
    for i, list_i in enumerate(adjacency_lists):
        current_list = []
        for j in list_i:
            if positions is None:
                current_list.append(1)
            else:
                dist = np.linalg.norm(positions[i] - positions[j])
                current_list.append(dist)
        if unweighted:
            weight_lists.append(len(current_list) * [1])
        else:
            weight_lists.append(current_list)

    return weight_lists


def random_circular_rotation(
    adjacency_lists: List[List[int]], seed: int
) -> List[List[int]]:
    """this function randomly shuffles the adjacency list"""
    np.random.seed(seed)
    for index in range(len(adjacency_lists)):
        shift = np.random.randint(low=0, high=len(adjacency_lists[index]))
        rotated_adjacency_list = np.roll(
            np.array(adjacency_lists[index]), shift=shift
        ).tolist()
        adjacency_lists[index] = rotated_adjacency_list
    return adjacency_lists


def neighbors_in_cyclic_order(face: List[int], vertex_index: int) -> List[int]:
    """this function returns neighbors of current vertex in cyclic order.
    Lipton-Tarjan algorithm only works when the neighbor node indices are ordered either clockwise or anti-clockwise
    """
    v1, v2, v3 = face
    if v1 == vertex_index:
        return [v2, v3]
    if v2 == vertex_index:
        return [v3, v1]
    return [v1, v2]


def trimesh_to_adjacency_matrices(mesh: trimesh.base, seed: int = 0) -> List[List[int]]:
    """
    given a trimesh object, this function will output the adjacency lists
    """
    graph = trimesh.graph.vertex_adjacency_graph(mesh)
    vertices = list(graph.nodes)
    faces = mesh.faces
    faces_adj_to_vertices = []
    adjacency_lists = []
    for _ in range(len(vertices)):
        faces_adj_to_vertices.append([])
        adjacency_lists.append([])
    for index in range(len(faces)):
        v1, v2, v3 = faces[index]
        faces_adj_to_vertices[v1].append(index)
        faces_adj_to_vertices[v2].append(index)
        faces_adj_to_vertices[v3].append(index)
    for index in range(len(faces_adj_to_vertices)):
        vertex_adjacency_list = []
        edge_dict = dict()
        first_vertex = 0
        for face_index in faces_adj_to_vertices[index]:
            x, y = neighbors_in_cyclic_order(faces[face_index], index)
            edge_dict[x] = y
            first_vertex = x
        next_vertex = first_vertex
        while True:
            vertex_adjacency_list.append(next_vertex)
            next_vertex = edge_dict[next_vertex]
            if next_vertex == first_vertex:
                break
        adjacency_lists[index] = vertex_adjacency_list
    return random_circular_rotation(adjacency_lists, seed)


def adjacency_list_to_sparse_matrix(adjacency_lists: List[List[int]]):
    """
    given an adjacency list, this function will return the scipy sparse matrix of it
    """
    row_idx_list = []
    rwo_content_list = []
    for i_idx, i_list in enumerate(adjacency_lists):
        for j_value in i_list:
            row_idx_list.append(i_idx)
            rwo_content_list.append(j_value)
    n_vertices = row_idx_list[-1] + 1
    V = [1] * len(row_idx_list)

    sparse_adjacency_matrix = scipy.sparse.coo_matrix(
        (V, (row_idx_list, rwo_content_list)), shape=(n_vertices, n_vertices)
    )
    return sparse_adjacency_matrix


def calculate_interpolation_metrics(
    true_fields: np.ndarray, interpolated_fields: np.ndarray, verbose: bool = False
):
    """
    this function calculates the frobenius norma and cosine similarity between predicted and true graph fields.

    true_fields and interpolated_fields: both should have dimension of N by d, with N represents number of nodes,
                                         and d represents the dimension of graph field features.
    """

    frobenius_norm = np.linalg.norm(true_fields - interpolated_fields, ord="fro")
    cosine_similarity = np.mean(
        (true_fields * interpolated_fields).sum(axis=-1)
        / np.linalg.norm(true_fields, axis=-1)
        / np.linalg.norm(interpolated_fields, axis=-1)
    )
    if verbose:
        print(
            "Frobenious Norm: {}\nCosine Similarity: {}".format(
                frobenius_norm, cosine_similarity
            )
        )
    return frobenius_norm, cosine_similarity


def reset_mask_ratio(mesh_data, mask_ratio, unweighted=False):

    adjacency_list = trimesh_to_adjacency_matrices(mesh_data)
    weight_list = generate_weights_from_adjacency_list(
        adjacency_list, mesh_data.vertices, unweighted=unweighted
    )

    vertices = list(
        np.arange(mesh_data.vertices.shape[0])
    )  # mesh_data.vertices # mesh_data['vertices']
    all_fields = (
        mesh_data.vertex_normals
    )  # the first three columns represent velocities

    world_pos = mesh_data.vertices  # mesh_data['world_pos']
    n_vertices = len(vertices)

    # divide vertices into known vertices and vertices to be interpolated
    random.seed(0)
    vertices_interpolate = random.sample(vertices, int(mask_ratio * n_vertices))
    vertices_known = list(set(vertices) - set(vertices_interpolate))
    true_fields = all_fields[vertices_interpolate]
    vertices_interpolate_pos = world_pos[vertices_interpolate]
    n_vertices_interpolate = len(vertices_interpolate)

    # field_known represents the existed fields on the manifold
    # our goal is to predict the fields that is unknown (the points to be interpolated)
    field_known = copy.deepcopy(all_fields)
    field_known[vertices_interpolate] = 0
    ones_known = np.ones(shape=(len(field_known), 1))
    ones_known[vertices_interpolate] = 0

    return (
        adjacency_list,
        weight_list,
        vertices,
        all_fields,
        world_pos,
        n_vertices,
        vertices_interpolate,
        vertices_known,
        true_fields,
        vertices_interpolate_pos,
        n_vertices_interpolate,
        field_known,
        ones_known,
    )
