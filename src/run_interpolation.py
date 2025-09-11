import argparse
import sys
import numpy as np
import scipy
import trimesh
import thingi10k
import copy
import time
import gc
import json

from grf import *
from integrators import *
from utils import *


def load_and_prepare_mesh(mesh_id):
    """Loads mesh data using thingi10k and preprocesses vertices."""
    thingi10k.init()  # Ensure thingi10k is initialized
    data = thingi10k.dataset(mesh_id)
    vertices, facets = thingi10k.load_file(data["file_path"][0])

    # Preprocess vertices
    vertices = vertices - vertices.mean(axis=0)
    vertices = vertices / np.linalg.norm(vertices, axis=1).max()

    mesh_data = trimesh.Trimesh(vertices=vertices, faces=facets)

    return mesh_data


def create_integrator(
    integrator_type,
    mu,
    adjacency_list,
    weight_list,
    func,
    normalize=True,
    p_halt=0.1,
    num_walks=4,
    tied=False,
):
    """Instantiates and returns the correct integrator based on type and hyperparameters."""
    if integrator_type == "brute_force":
        return BruteForceGraphIntegrator(
            mu, adjacency_list, weight_list, normalize=normalize
        )
    elif integrator_type == "grf":
        return GRFGraphIntegrator(
            mu, adjacency_list, weight_list, p_halt, num_walks, func
        )
    elif integrator_type == "grf_plus":
        return GRFPlusGraphIntegrator(
            mu, adjacency_list, weight_list, p_halt, num_walks, func, tied=tied
        )
    else:
        raise ValueError(f"Unknown integrator type: {integrator_type}")


def perform_interpolation(interpolator, field_known, ones_known):
    """Performs interpolation using the provided interpolator."""
    interpolated_fields = interpolator.interpolate(
        copy.deepcopy(field_known)
    ) / interpolator.interpolate(copy.deepcopy(ones_known))
    # Normalize the interpolated fields
    # Handle potential division by zero if a norm is zero
    norms = np.linalg.norm(interpolated_fields, axis=1, keepdims=True)
    # interpolated_fields = np.divide(interpolated_fields, norms, where=norms != 0)
    interpolated_fields = interpolated_fields / norms
    return interpolated_fields


def main():
    parser = argparse.ArgumentParser(
        description="Perform mesh interpolation using different integrators."
    )
    parser.add_argument(
        "--mesh_id", type=int, help="ID of the mesh to use for interpolation."
    )
    parser.add_argument(
        "integrator_type",
        type=str,
        choices=["brute_force", "grf", "grf_plus"],
        help="Type of integrator to use (brute_force, grf, grf_plus).",
    )
    parser.add_argument(
        "--unweighted", type=bool, default=False, help="Use weighted adj matrices"
    )
    parser.add_argument(
        "--p_halt", type=float, default=0.1, help="Use weighted adj matrices"
    )
    parser.add_argument("--normalize", type=bool, default=True, help="Normalize adj")
    parser.add_argument("--tied", type=bool, default=False, help="Re-use walks")
    parser.add_argument("--num_walks", type=int, default=4, help="Normalize adj")
    parser.add_argument(
        "--functions_num",
        type=int,
        default=6,
        help="Use right modulation functions from the list of all functions",
    )
    parser.add_argument("--mu", type=float, default=.8, 
                        help="regularization for convergence")

    # Check if running in a Jupyter environment and pass empty args if so
    if "ipykernel" in sys.modules:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

   
    mask_ratio = 0.8 
    mu = args.mu

    mesh_id = args.mesh_id
    integrator_type = args.integrator_type

    modulation = ModulationFunctions()
    groundtruth_kernels = GroundtruthKernels()

    func = modulation.functions[args.functions_num]

    print(f"Mesh ID: {mesh_id}")
    print(f"Integrator Type: {integrator_type}")

    # Load and prepare mesh data
    mesh_data = load_and_prepare_mesh(mesh_id)

    (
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
    ) = reset_mask_ratio(mesh_data, mask_ratio, unweighted=args.unweighted)

    # Create the integrator

    start_time = time.time()
    integrator = create_integrator(
        integrator_type,
        mu,
        adjacency_list,
        weight_list,
        func=func,
        normalize=args.normalize,
        p_halt=args.p_halt,
        num_walks=args.num_walks,
        tied=args.tied,
    )
    end_time = time.time()
    elapsed = end_time - start_time

    # Perform interpolation and calculate metrics (steps for later subtasks)
    interpolator = Interpolator(integrator, vertices_known, vertices_interpolate)
    interpolated_fields = perform_interpolation(interpolator, field_known, ones_known)
    frobenius_norm, cosine_similarity = calculate_interpolation_metrics(
        true_fields, interpolated_fields
    )

    print(f"Frobenius Norm: {frobenius_norm}")
    print(f"Cosine Similarity: {cosine_similarity}")
    print(f"Time for preprocessing: {elapsed}")

    # Create a dictionary to store the metrics
    metrics_dict = {
        "frobenius_norm": frobenius_norm,
        "cosine_similarity": cosine_similarity,
        "time": elapsed,
        "integrator": integrator_type,
        "num_vertices": len(mesh_data.vertices)
    }

    # Define the filename for the JSON output
    output_filename = f"interpolation_metrics_{mesh_id}_{integrator_type}.json"

    # Save the dictionary to a JSON file
    with open(output_filename, "w") as f:
        json.dump(metrics_dict, f, indent=4)


if __name__ == "__main__":
    main()
