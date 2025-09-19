import numpy as np
import scipy

from grf import *
from utils import *


class BruteForceGraphIntegrator:
    def __init__(self, mu, graph_adj_lists, weight_list, normalize=True):
        super().__init__()
        self.M = get_adj_mat(graph_adj_lists, weight_list).toarray()
        if normalize:
            self.M = get_U_matrix(self.M, mu)
            self.M = scipy.sparse.linalg.expm(mu * self.M)
        else:
            self.M = scipy.sparse.linalg.expm(mu * self.M)

    def integrate(self, X_tensor):
        return np.einsum("mn,n...->m...", self.M, X_tensor)

    def get_m_matrix(self):
        return self.M


class AlMohyGraphIntegrator:
    def __init__(self, mu, graph_adj_lists, weight_list, normalize=True):
        super().__init__()
        self.M = get_adj_mat(graph_adj_lists, weight_list).toarray()
        if normalize:
            self.M = get_U_matrix(self.M, mu)

    def integrate(self, X_tensor):
        return scipy.sparse.linalg.expm_multiply(self.M, X_tensor)

    def get_m_matrix(self):
        raise ValueError("This method does not compute the kernel")


class GRFGraphIntegrator:
    def __init__(
        self,
        mu,
        graph_adj_lists,
        weight_list,
        p_halt,
        num_walks,
        func,
    ):
        super().__init__()
        self.M = get_adj_mat(graph_adj_lists, weight_list).toarray()
        self.M = get_U_matrix(self.M, mu)
        all_walks_list = get_all_walks_list(graph_adj_lists, p_halt, num_walks)
        self.M = get_approx_gram_mat(
            self.M, graph_adj_lists, p_halt, all_walks_list, func
        )

    def integrate(self, X_tensor):
        return np.einsum("mn,n...->m...", self.M, X_tensor)

    def get_m_matrix(self):
        return self.M


class GRFPlusGraphIntegrator:
    def __init__(
        self, mu, graph_adj_lists, weight_list, p_halt, num_walks, func, tied=False
    ):
        super().__init__()
        self.M = get_adj_mat(graph_adj_lists, weight_list).toarray()
        self.M = get_U_matrix(self.M, mu)
        all_walks_list = get_all_walks_list(graph_adj_lists, p_halt, num_walks)
        if tied:
            self.M = super_get_approx_gram_mat(
                self.M, graph_adj_lists, p_halt, all_walks_list, all_walks_list, func
            )
        else:
            all_walks_list_1 = get_all_walks_list(graph_adj_lists, p_halt, num_walks)
            self.M = super_get_approx_gram_mat(
                self.M, graph_adj_lists, p_halt, all_walks_list, all_walks_list_1, func
            )

    def integrate(self, X_tensor):
        return np.einsum("mn,n...->m...", self.M, X_tensor)

    def get_m_matrix(self):
        return self.M


class Interpolator:
    """
    given an integrator (for example, brute force), as well as the position of points to be interpolated,
    this function will do interpolation for these points based on other known points on the mesh graph data
    """

    def __init__(
        self, integrator, vertices_known: List[int], vertices_interpolate: List[int]
    ):
        """
        integrator: the integrator to be used. For example: brute_force integrator
        vertices_known: a list of integers representing the vertices known on the mesh graph,
                        which are used to predict the fields of the vertices to be interpolated
        vertices_interpolate: a list of intergers representing the vertices with unknown fields to be interpolated
        """
        self.integrator = integrator
        self.vertices_known = vertices_known
        self.vertices_interpolate = vertices_interpolate

    def interpolate(self, field: np.ndarray) -> np.ndarray:
        """
        this function predicts the fields for the vertices to be interpolated from existing vertices on the mesh graph data

        inputs: field is an numpy ndarray (for example, a matrix with size N by d representing node features).
                It can also be a numpy nparray with more than dimension of 2 as long as we can use it as input to integrate_graph_field function
                    in the integrator.
        """
        # since fields for vertices to be interpolated are unknown, we initialize them as zeros
        field[self.vertices_interpolate] = 0
        interpolated_fields = self.integrator.integrate(field)[
            self.vertices_interpolate
        ]
        return interpolated_fields
