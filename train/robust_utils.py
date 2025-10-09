import random
import re
import traceback
import random
from collections import defaultdict
from copy import deepcopy

def add_random_edges(edge_index, edge_texts, num_nodes, addition_rate):
    """
    根据添加边的扰动率添加边
    :param edge_index: 当前的边索引
    :param edge_texts: 当前的边文本
    :param num_nodes: 节点总数
    :param addition_rate: 添加边的扰动率
    :return: 更新后的边索引和边文本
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
        edge_texts.append("")  # 添加边时，边文本为空字符串
        existing_edges.add((source, target))

    return edge_index, edge_texts


def find_parent(parent, x):
    """查找节点的根父节点，使用路径压缩优化"""
    if parent[x] != x:
        parent[x] = find_parent(parent, parent[x])
    return parent[x]


def merge_nodes(node_texts, edge_index, edge_texts, merge_rate):
    """合并节点，根据合并率随机合并节点，并调整边索引和边文本"""
    num_nodes = len(node_texts)
    if num_nodes < 2 or merge_rate <= 0:
        return node_texts, edge_index, edge_texts
    
    # 计算需要合并的次数
    num_merges = int(num_nodes * merge_rate)
    if num_merges <= 0:
        return node_texts, edge_index, edge_texts
    
    # 初始化父节点数组和合并后的文本
    parent = list(range(num_nodes))
    merged_texts = [text for text in node_texts]
    
    # 随机合并根节点
    for _ in range(num_merges):
        # 找到所有当前的根节点
        roots = [i for i in range(num_nodes) if find_parent(parent, i) == i]
        if len(roots) < 2:
            break  # 无法继续合并
        
        u, v = random.sample(roots, 2)
        # 合并v的根节点到u的根节点
        parent[v] = u
        merged_texts[u] += ", " + merged_texts[v]
    
    # 收集所有剩余的根节点
    remaining_roots = []
    root_set = set()
    for i in range(num_nodes):
        root = find_parent(parent, i)
        if root == i:
            root_set.add(i)
    remaining_roots = list(root_set)
    remaining_roots.sort()  # 保证顺序一致性
    
    # 创建旧节点到新节点的映射
    old_to_new = {old: new for new, old in enumerate(remaining_roots)}
    new_node_texts = [merged_texts[root] for root in remaining_roots]
    new_num_nodes = len(new_node_texts)
    
    # 处理边，更新源和目标，并收集边文本
    edge_dict = defaultdict(list)
    for (s, t), text in zip(edge_index, edge_texts):
        root_s = find_parent(parent, s)
        root_t = find_parent(parent, t)
        if root_s == root_t:
            continue  # 忽略自环边
        if root_s not in old_to_new or root_t not in old_to_new:
            continue  # 理论上不会发生，确保鲁棒性
        new_s = old_to_new[root_s]
        new_t = old_to_new[root_t]
        edge_dict[(new_s, new_t)].append(text.strip())
    
    # 构建新的边索引和边文本
    new_edge_index = []
    new_edge_texts = []
    for (s, t) in edge_dict:
        new_edge_index.append([s, t])
        combined_text = ", ".join(filter(lambda x: x, edge_dict[(s, t)]))
        new_edge_texts.append(combined_text)
    
    return new_node_texts, new_edge_index, new_edge_texts


def perturb_graph_by_rate(graph_info, perturbation_rate, addition_rate=0.5, merge_rate=0.5):
    """
    根据扰动率对图进行扰动
    :param graph_path: 图文件路径
    :param max_node_num: 最大节点数限制
    :param perturbation_rate: 总扰动率
    :param addition_rate: 添加边的扰动率占总扰动率的比例
    :param merge_rate: 合并节点的扰动率占总扰动率的比例
    :return: 扰动后的图结构 (node_texts, edge_texts, edge_index) 或 None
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