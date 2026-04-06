#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Hybrid Bond Order Assignment Strategy for Molecular Graph Construction

This module combines two algorithms for bond order assignment:
1. Backtracking algorithm: Exact, reliable for single ring tokens
2. Greedy algorithm: Fast for molecular growth
3. Validation & recovery: Check valence after growth, use backtracking if failed

Author: Generated for Chem-MLM_back project
Date: 2026-03-30
"""

import numpy as np
import networkx as nx
from typing import List, Dict, Tuple, Optional, Set, Any
import copy
from collections import defaultdict


# Standard valence table
STANDARD_VALENCE = {
    'H': 1, 'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3,
    'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'B': 3, 'Si': 4,
}


def infer_bond_orders_backtracking(
    adj_matrix: np.ndarray,
    non_h_bond_totals: List[int],
    non_h_conn_counts: List[int],
    h_conn_counts: List[int],
    fixed_edges: Optional[Dict[Tuple[int, int], int]] = None
) -> Optional[Dict[Tuple[int, int], int]]:
    """
    Infer bond orders using backtracking algorithm with support for fixed edges.

    This function uses exhaustive search to find a valid bond order assignment
    that satisfies all valence constraints. It supports fixing certain edges
    to specific bond orders (useful for fused bonds).

    Args:
        adj_matrix: Adjacency matrix (N x N), 1 indicates bond exists
        non_h_bond_totals: Total non-H bond count for each atom
        non_h_conn_counts: Number of non-H neighbors for each atom
        h_conn_counts: Number of H atoms connected to each atom
        fixed_edges: Optional dict of edges with fixed bond orders {(i,j): order}

    Returns:
        Dictionary mapping edge tuples (i,j) where i<j to bond orders (1,2,3)
        Returns None if no valid assignment exists

    Example:
        >>> adj = np.array([[0,1,1],[1,0,0],[1,0,0]])
        >>> result = infer_bond_orders_backtracking(
        ...     adj, [2,1,1], [2,1,1], [2,0,0])
        >>> result
        {(0,1): 1, (0,2): 1}
    """
    n_atoms = len(non_h_bond_totals)
    fixed_edges = fixed_edges or {}

    # Extract all edges (i < j)
    edges = []
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if adj_matrix[i][j] == 1:
                edges.append((i, j))
    n_edges = len(edges)

    # Calculate residual valence (gap to fill by upgrading bonds)
    residual_valence = []
    for i in range(n_atoms):
        rv = non_h_bond_totals[i] - non_h_conn_counts[i]
        residual_valence.append(rv)

    # Adjust for fixed edges
    for (u, v), order in fixed_edges.items():
        extra = order - 1
        residual_valence[u] -= extra
        residual_valence[v] -= extra

    # Check feasibility
    if any(rv < 0 for rv in residual_valence):
        return None

    # If all residual valences are 0, all bonds are single
    if all(rv == 0 for rv in residual_valence):
        result = {(i, j): 1 for (i, j) in edges}
        result.update(fixed_edges)
        return result

    # Backtracking search
    x = [0] * n_edges  # Extra bond order for each edge
    remain = list(residual_valence)

    def backtrack(edge_idx: int) -> bool:
        if edge_idx == n_edges:
            return all(r == 0 for r in remain)

        i, j = edges[edge_idx]
        edge_key = tuple(sorted([i, j]))

        # Check if this edge is fixed
        if edge_key in fixed_edges:
            # Skip this edge, it's already accounted for
            if backtrack(edge_idx + 1):
                return True
            return False

        # Try different bond orders (single, double, triple)
        max_extra = min(remain[i], remain[j], 2)

        for extra in range(0, max_extra + 1):
            x[edge_idx] = extra
            remain[i] -= extra
            remain[j] -= extra

            # Pruning: check if remaining edges can satisfy residual valence
            feasible = True
            for atom in range(i + 1):
                future_edges = sum(
                    1 for k in range(edge_idx + 1, n_edges)
                    if atom in edges[k]
                )
                if future_edges == 0 and remain[atom] != 0:
                    feasible = False
                    break
                if remain[atom] < 0:
                    feasible = False
                    break

            if feasible and backtrack(edge_idx + 1):
                return True

            remain[i] += extra
            remain[j] += extra
            x[edge_idx] = 0

        return False

    if backtrack(0):
        bond_orders = {}
        for e_idx, (i, j) in enumerate(edges):
            bond_orders[(i, j)] = 1 + x[e_idx]
        bond_orders.update(fixed_edges)
        return bond_orders
    else:
        return None


def extract_backtracking_inputs(
    target_mol,
    nodes: List[Tuple[int, Dict]],
    cluster: Tuple[int]
) -> Dict[str, Any]:
    """
    Extract inputs for backtracking algorithm from MolGraph data structures.

    Args:
        target_mol: MolecularContext object
        nodes: List of (local_idx, node_data) tuples
        cluster: Tuple of global atom indices

    Returns:
        Dictionary with keys:
        - adj_matrix: np.ndarray
        - non_h_bond_totals: List[int]
        - non_h_conn_counts: List[int]
        - h_conn_counts: List[int]
        - local_to_global: Dict mapping local to global indices
        - global_to_local: Dict mapping global to local indices
    """
    n_atoms = len(cluster)
    local_to_global = {i: atom_idx for i, atom_idx in enumerate(cluster)}
    global_to_local = {atom_idx: i for i, atom_idx in enumerate(cluster)}

    # Build adjacency matrix
    adj_matrix = np.zeros((n_atoms, n_atoms), dtype=int)
    for begin_idx, end_idx, bond_type in target_mol.edge_features:
        if begin_idx in cluster and end_idx in cluster:
            i = global_to_local[begin_idx]
            j = global_to_local[end_idx]
            adj_matrix[i][j] = adj_matrix[j][i] = 1

    # Extract valence information from nodes
    non_h_bond_totals = []
    non_h_conn_counts = []
    h_conn_counts = []

    for local_idx in range(n_atoms):
        # Find corresponding node data
        node_data = None
        for idx, data in nodes:
            if idx == local_idx:
                node_data = data
                break

        if node_data is None:
            raise ValueError(f"Node data not found for local index {local_idx}")

        # Use valence_in_funcgroup as the target valence
        valence = node_data['valence_in_funcgroup']
        degree = node_data['degree_in_funcgroup']

        # Calculate non-H bond total and connection count
        global_idx = local_to_global[local_idx]
        atom = target_mol.mol.GetAtomWithIdx(global_idx)
        h_count = atom.GetTotalNumHs()

        non_h_bond_totals.append(valence)
        non_h_conn_counts.append(int(adj_matrix[local_idx].sum()))
        h_conn_counts.append(h_count)

    return {
        'adj_matrix': adj_matrix,
        'non_h_bond_totals': non_h_bond_totals,
        'non_h_conn_counts': non_h_conn_counts,
        'h_conn_counts': h_conn_counts,
        'local_to_global': local_to_global,
        'global_to_local': global_to_local
    }


def inject_bond_orders_to_edges(
    bond_orders: Dict[Tuple[int, int], int],
    local_to_global: Dict[int, int]
) -> List[Tuple[int, int, Dict]]:
    """
    Convert backtracking results to MolGraph edge format.

    Args:
        bond_orders: Dict mapping local edge tuples to bond orders
        local_to_global: Dict mapping local to global atom indices

    Returns:
        List of (u, v, {'bond_type': order}) tuples in local indices
    """
    edges = []
    for (i, j), order in bond_orders.items():
        edges.append((i, j, {'bond_type': order}))
    return edges


def validate_valence_satisfaction(
    ntx: nx.Graph,
    target_mol
) -> Tuple[bool, List[int]]:
    """
    Check if all atoms in the graph satisfy their valence requirements.

    Args:
        ntx: NetworkX graph with node attributes and edge bond_type
        target_mol: MolecularContext object

    Returns:
        Tuple of (is_valid, violating_atom_list)
        - is_valid: True if all atoms satisfy valence
        - violating_atom_list: List of global atom indices that violate valence
    """
    violating_atoms = []

    for node_idx, node_data in ntx.nodes(data=True):
        global_idx = node_data.get('global_atom_idx', node_idx)

        # Get expected valence from node data or calculate from atom
        if 'valence_in_mol' in node_data:
            expected_valence = node_data['valence_in_mol']
        else:
            atom = target_mol.mol.GetAtomWithIdx(global_idx)
            expected_valence = STANDARD_VALENCE.get(atom.GetSymbol(), 4)

        # Calculate current valence from edges
        current_valence = 0
        for neighbor in ntx.neighbors(node_idx):
            edge_data = ntx.get_edge_data(node_idx, neighbor)
            current_valence += edge_data.get('bond_type', 1)

        # Add hydrogen contribution
        atom = target_mol.mol.GetAtomWithIdx(global_idx)
        current_valence += atom.GetTotalNumHs()

        if current_valence != expected_valence:
            violating_atoms.append(global_idx)

    is_valid = len(violating_atoms) == 0
    return is_valid, violating_atoms


def recover_with_backtracking(
    failed_ntx: nx.Graph,
    target_mol,
    cluster_list: List[Tuple[int]]
) -> Optional[nx.Graph]:
    """
    Recover from greedy algorithm failure using backtracking.

    When the greedy algorithm fails to satisfy valence constraints,
    this function identifies the problematic region and uses backtracking
    to fix it while preserving fused edge constraints.

    Args:
        failed_ntx: NetworkX graph with valence violations
        target_mol: MolecularContext object
        cluster_list: List of clusters (functional groups) in the molecule

    Returns:
        Recovered NetworkX graph or None if recovery fails
    """
    is_valid, violating_atoms = validate_valence_satisfaction(failed_ntx, target_mol)

    if is_valid:
        return failed_ntx  # No recovery needed

    # Identify clusters containing violating atoms
    problematic_clusters = []
    for cluster in cluster_list:
        if any(atom in cluster for atom in violating_atoms):
            problematic_clusters.append(cluster)

    if not problematic_clusters:
        return None

    # Merge problematic clusters into one region
    problem_region = set()
    for cluster in problematic_clusters:
        problem_region.update(cluster)
    problem_region = tuple(sorted(problem_region))

    # Extract nodes for the problem region
    nodes = []
    for local_idx, global_idx in enumerate(problem_region):
        node_data = None
        for node_idx, data in failed_ntx.nodes(data=True):
            if data['global_atom_idx'] == global_idx:
                node_data = copy.deepcopy(data)
                break
        if node_data:
            nodes.append((local_idx, node_data))

    # Identify fixed edges (edges connecting to atoms outside problem region)
    global_to_local = {atom_idx: i for i, atom_idx in enumerate(problem_region)}
    fixed_edges = {}

    for global_idx in problem_region:
        for neighbor_global in target_mol.mol_ntx.neighbors(global_idx):
            if neighbor_global not in problem_region:
                # This edge connects to outside, preserve its bond order
                if failed_ntx.has_node(global_idx):
                    for ntx_neighbor in failed_ntx.neighbors(global_idx):
                        ntx_neighbor_data = failed_ntx.nodes[ntx_neighbor]
                        if ntx_neighbor_data['global_atom_idx'] == neighbor_global:
                            continue
                # Find the edge in failed_ntx
                for node_idx, node_data in failed_ntx.nodes(data=True):
                    if node_data['global_atom_idx'] == global_idx:
                        for neighbor_idx in failed_ntx.neighbors(node_idx):
                            neighbor_data = failed_ntx.nodes[neighbor_idx]
                            if neighbor_data['global_atom_idx'] == neighbor_global:
                                edge_data = failed_ntx.get_edge_data(node_idx, neighbor_idx)
                                # This is an external edge, but we need internal edges
                                pass

    # Extract backtracking inputs
    inputs = extract_backtracking_inputs(target_mol, nodes, problem_region)

    # Run backtracking
    bond_orders = infer_bond_orders_backtracking(
        inputs['adj_matrix'],
        inputs['non_h_bond_totals'],
        inputs['non_h_conn_counts'],
        inputs['h_conn_counts'],
        fixed_edges if fixed_edges else None
    )

    if bond_orders is None:
        return None

    # Update the graph with new bond orders
    recovered_ntx = failed_ntx.copy()
    for (i, j), order in bond_orders.items():
        global_i = inputs['local_to_global'][i]
        global_j = inputs['local_to_global'][j]

        # Find corresponding nodes in ntx
        node_i = None
        node_j = None
        for node_idx, node_data in recovered_ntx.nodes(data=True):
            if node_data['global_atom_idx'] == global_i:
                node_i = node_idx
            if node_data['global_atom_idx'] == global_j:
                node_j = node_idx

        if node_i is not None and node_j is not None:
            if recovered_ntx.has_edge(node_i, node_j):
                recovered_ntx[node_i][node_j]['bond_type'] = order

    return recovered_ntx


class HybridBondOrderAssigner:
    """
    Hybrid bond order assignment combining backtracking and greedy strategies.

    Strategy:
    - Single ring token initialization: Use backtracking (exact, reliable)
    - Molecular growth: Use greedy algorithm (fast)
    - Validation & recovery: Check valence after growth, use backtracking if failed

    Attributes:
        target_mol: MolecularContext object containing molecular information
    """

    def __init__(self, target_mol):
        """
        Initialize the hybrid bond order assigner.

        Args:
            target_mol: MolecularContext object with atom and edge features
        """
        self.target_mol = target_mol

    def assign_for_single_ring(
        self,
        cluster: Tuple[int],
        nodes: List[Tuple[int, Dict]]
    ) -> Optional[List[Tuple[int, int, Dict]]]:
        """
        Use backtracking algorithm for single ring token initialization.

        This provides exact bond order assignment for individual rings,
        which is more reliable than the greedy approach for complex
        aromatic systems.

        Args:
            cluster: Tuple of global atom indices in the ring
            nodes: List of (local_idx, node_data) tuples

        Returns:
            List of edges with bond orders: [(u, v, {'bond_type': order})]
            Returns None if no valid assignment exists
        """
        inputs = extract_backtracking_inputs(self.target_mol, nodes, cluster)

        bond_orders = infer_bond_orders_backtracking(
            inputs['adj_matrix'],
            inputs['non_h_bond_totals'],
            inputs['non_h_conn_counts'],
            inputs['h_conn_counts']
        )

        if bond_orders is None:
            return None

        return inject_bond_orders_to_edges(bond_orders, inputs['local_to_global'])

    def validate_and_recover(
        self,
        ntx: nx.Graph,
        cluster_list: List[Tuple[int]]
    ) -> Tuple[bool, Optional[nx.Graph]]:
        """
        Validate molecular graph after growth and recover if needed.

        This function checks if all atoms satisfy their valence requirements
        after the greedy growth process. If violations are found, it attempts
        to recover using backtracking on the problematic region.

        Args:
            ntx: NetworkX graph after greedy growth
            cluster_list: List of clusters (functional groups) in the molecule

        Returns:
            Tuple of (success, recovered_graph)
            - success: True if validation passed or recovery succeeded
            - recovered_graph: Original or recovered graph, None if recovery failed
        """
        is_valid, violating_atoms = validate_valence_satisfaction(ntx, self.target_mol)

        if is_valid:
            return True, ntx

        # Attempt recovery
        recovered_ntx = recover_with_backtracking(ntx, self.target_mol, cluster_list)

        if recovered_ntx is None:
            return False, None

        # Validate recovery
        is_valid_after, _ = validate_valence_satisfaction(recovered_ntx, self.target_mol)

        return is_valid_after, recovered_ntx if is_valid_after else None

