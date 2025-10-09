import random
import re
import traceback
import random
from collections import defaultdict
from copy import deepcopy

def add_random_edges(edge_index, edge_texts, num_nodes, addition_rate):
    """
    Add edges according to the perturbation rate for edge additions.
    :param edge_index: current edge indices
    :param edge_texts: current edge texts
    :param num_nodes: total number of nodes
    :param addition_rate: perturbation rate for adding edges
    :return: updated edge indices and edge texts
    """
    existing_edges = set(tuple(edge) for edge in edge_index)
    num_additions = int(len(edge_index) * addition_rate)

    for _ in range(num_additions):
        source = random.randint(0, num_nodes - 1)
        target = random.randint(0, num_nodes - 1)
        while source == target or (source, target) in existing_edges:
            source = random.randint(0, num_nodes - 1)
            target = random.randint(0, num_nodes - 1)
        edge_index.append([source, target])
        edge_texts.append("")  # edge text is empty when adding an edge
        existing_edges.add((source, target))

    return edge_index, edge_texts


def find_parent(parent, x):
    """Find the root parent of a node with path compression."""
    if parent[x] != x:
        parent[x] = find_parent(parent, parent[x])
    return parent[x]


def merge_nodes(node_texts, edge_index, edge_texts, merge_rate):
    """Merge nodes at random according to the merge rate and update edges and texts."""
    num_nodes = len(node_texts)
    if num_nodes < 2 or merge_rate <= 0:
        return node_texts, edge_index, edge_texts
    
    # Calculate the number of merges
    num_merges = int(num_nodes * merge_rate)
    if num_merges <= 0:
        return node_texts, edge_index, edge_texts
    
    # Initialize parent array and merged texts
    parent = list(range(num_nodes))
    merged_texts = [text for text in node_texts]
    
    # Randomly merge root nodes
    for _ in range(num_merges):
        # Find all current root nodes
        roots = [i for i in range(num_nodes) if find_parent(parent, i) == i]
        if len(roots) < 2:
            break  # cannot merge further
        
        u, v = random.sample(roots, 2)
        # Merge v's root into u's root
        parent[v] = u
        merged_texts[u] += ", " + merged_texts[v]
    
    # Collect all remaining root nodes
    remaining_roots = []
    root_set = set()
    for i in range(num_nodes):
        root = find_parent(parent, i)
        if root == i:
            root_set.add(i)
    remaining_roots = list(root_set)
    remaining_roots.sort()  # ensure consistent order
    
    # Create mapping from old to new node ids
    old_to_new = {old: new for new, old in enumerate(remaining_roots)}
    new_node_texts = [merged_texts[root] for root in remaining_roots]
    new_num_nodes = len(new_node_texts)
    
    # Process edges: update sources/targets and collect edge texts
    edge_dict = defaultdict(list)
    for (s, t), text in zip(edge_index, edge_texts):
        root_s = find_parent(parent, s)
        root_t = find_parent(parent, t)
        if root_s == root_t:
            continue  # ignore self-loops
        if root_s not in old_to_new or root_t not in old_to_new:
            continue  # should not happen; for robustness
        new_s = old_to_new[root_s]
        new_t = old_to_new[root_t]
        edge_dict[(new_s, new_t)].append(text.strip())
    
    # Build new edge indices and texts
    new_edge_index = []
    new_edge_texts = []
    for (s, t) in edge_dict:
        new_edge_index.append([s, t])
        combined_text = ", ".join(filter(lambda x: x, edge_dict[(s, t)]))
        new_edge_texts.append(combined_text)
    
    return new_node_texts, new_edge_index, new_edge_texts


def perturb_graph_by_rate(graph_info, perturbation_rate, addition_rate=0.5, merge_rate=0.5):
    """
    Apply perturbations to the graph according to the provided rates.
    :param graph_path: path to the graph file
    :param max_node_num: maximum number of nodes constraint
    :param perturbation_rate: overall perturbation rate
    :param addition_rate: fraction of perturbation rate for adding edges
    :param merge_rate: fraction of perturbation rate for merging nodes
    :return: perturbed graph (node_texts, edge_texts, edge_index) or None
    """
    if graph_info is None:
        return None

    node_texts, edge_texts, edge_index = deepcopy(graph_info)
    num_nodes = len(node_texts)
    num_edges = len(edge_index)

    if num_nodes < 10:
        return graph_info

    # 计算添加边和合并节点的实际扰动率
    actual_addition_rate = perturbation_rate * addition_rate
    actual_merge_rate = perturbation_rate * merge_rate

    # 添加边
    edge_index, edge_texts = add_random_edges(edge_index, edge_texts, num_nodes, actual_addition_rate)

    # 合并节点
    node_texts, edge_index, edge_texts = merge_nodes(node_texts, edge_index, edge_texts, actual_merge_rate)

    return node_texts, edge_texts, edge_index


# 示例用法
if __name__ == "__main__":
    pass