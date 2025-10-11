import torch
import re
import traceback
from typing import Dict, List
import json
import os
from nltk import sent_tokenize
from tqdm import tqdm
from robust_utils import perturb_graph_by_rate
import numpy as np


def extract_graph_format(graph_path, max_node_num):
    """
    graph_info: Tuple[node_texts, edge_texts, edge_index]
    """
    nodes = {}
    edges = []
    edge_labels = {}
    try:
        f = open(graph_path, encoding="utf-8")
        for line in f.readlines():
            node_match = re.match(r'\s*(\w+)\s*\[label="?(.*?)"?\]', line)
            if node_match:
                node_id = node_match.group(1)
                node_label = node_match.group(2)
                nodes[node_id] = node_label

            # Match edges
            edge_match = re.match(r'\s*(\w+)\s*->\s*(\w+)\s*(\[label="?(.*?)"?\])?', line)
            if edge_match:
                source = edge_match.group(1)
                target = edge_match.group(2)
                edge_label = edge_match.group(4) if edge_match.group(4) else ""
                edges.append((source, target))
                edge_labels[(source, target)] = edge_label
        
        # Build node_texts
        node_texts = list(nodes.values())
        if max_node_num != -1 and (len(node_texts) > max_node_num or len(node_texts) == 0):
            return None

        # Build edge_texts
        edge_texts = [edge_labels.get((source, target), "") for source, target in edges]

        # Build edge_index
        edge_index = []
        for source, target in edges:
            source_idx = list(nodes.keys()).index(source)
            target_idx = list(nodes.keys()).index(target)
            edge_index.append((source_idx, target_idx))
    except Exception as e:
        traceback.print_exc()
        return None
    else:    
        return node_texts, edge_texts, edge_index
            

class DocGraphPairs():
    def __init__(self, queries_path: str, corpus: Dict, graph_dir: str, max_node_num: int=50, perturbation_rate=0.2, use_perturbation=True) -> None:
        """
        Args:
            queries_path: 数据集路径
            corpus: 文档语料库
            negative_per_item: 每个查询采样的负样本数
        """
        super().__init__()
        from transformers import RobertaTokenizer
        self.perturbation_rate = perturbation_rate
        
        self.doc_cache = json.load(open("dataset/doc_cache.json", encoding="utf-8"))
        self.remove_n, self.n_count = 0, 0
        self.tokenizer: RobertaTokenizer = RobertaTokenizer.from_pretrained("./roberta-base-adapt")
        self.max_node_num = max_node_num
        self.dataset = json.load(open(queries_path, encoding="utf-8"))
        self.corpus = corpus
        self.key2safekey = json.load(open(os.path.join(graph_dir, "key2safe_key.json"), encoding="utf-8"))
        self.graph_dir = graph_dir
        exist_key = {}
        self.doc_graph_pairs = []
        self.perturbation_doc_graph_pairs = []
        self.query2dockey = []
        self.dockey2pairsindex = {}
        self.use_perturbation = use_perturbation

        self.path_not_exist = []
        self.graph_extraction_error = []
        print(f"Loading documents and graph....")
        for i, item in enumerate(tqdm(self.dataset)):
            query = self._get_query(item)
            valid_keys = []
            pos_key = f"{item['title']}-{item['method']}"
            negative_keys = [f"{info['title']}-{info['method']}" for info in item["negative"]]
            if not exist_key.get(pos_key):
                res = self._insert_pair(pos_key)
                if res:
                    exist_key[pos_key] = True
                    valid_keys.append(pos_key)
            else:
                valid_keys.append(pos_key)
            
            for neg_key in negative_keys:
                if not exist_key.get(neg_key):
                    res = self._insert_pair(neg_key)
                    if res:
                        exist_key[neg_key] = True
                        valid_keys.append(neg_key)
                else:
                    valid_keys.append(neg_key)
            
            self.query2dockey.append((query, valid_keys))
        
        print(f"Valid doc_graph_pairs num: {len(self.doc_graph_pairs)}")
        # json.dump(self.doc_cache, open("mix_query/doc_cache.json", mode="w", encoding="utf-8"), indent=2)
        
    
    def get_sub_queries(self, query_path):
        """
        Given the train/test query file path, return query2dockey subset for these queries.
        """
        data = json.load(open(query_path, encoding="utf-8"))
        result = []
        for item in data:
            query = self._get_query(item)
            for t in self.query2dockey:
                if query == t[0]:
                    result.append(t)
                    break
        return result
    
    
    def _insert_pair(self, key):
        if key in self.doc_cache:
            doc = self.doc_cache[key]
        else:
            doc = self._get_doc(key)
            self.doc_cache[key] = doc
        if self.use_perturbation:
            graph_info, perturbation_graph_info = self._get_graph(key)
        else:
            graph_info = self._get_graph(key)
            
        if doc and graph_info:
            if self.use_perturbation:
                self.doc_graph_pairs.append((doc, graph_info, perturbation_graph_info))
            else:
                self.doc_graph_pairs.append((doc, graph_info))
            self.dockey2pairsindex[key] = len(self.doc_graph_pairs) - 1
            return True
        return False
    
    def _get_doc(self, key):
        """
        Get the document string. Manually concatenated; key is `title-method`.
        Args:
            key: concatenation of title and method
        """
        doc = self.corpus[key]
        title, method, summary, steps = doc["title"], doc["method"], doc["summary"], doc["steps"]

        steps_sents = [sent_tokenize(step) for step in steps]
        steps_sents_tokens = []
        total_length = 0
        for sents in steps_sents:
            sents_tokens = []
            for sent in sents:
                tokens = self.tokenizer.encode_plus(sent, padding=False, add_special_tokens=False)
                total_length += len(tokens.input_ids)
                sents_tokens.append(tokens)
            
            steps_sents_tokens.append(sents_tokens)

                
        if total_length > 512:
            # Remove n sentences from each step until total token length < 512
            steps_sents_tokens, remove_n = iterative_remove_sents(steps_sents_tokens, total_length)
            self.remove_n += remove_n
            self.n_count += 1
            
            new_steps = []
            for i, sents in enumerate(steps_sents):
                sents_tokens = steps_sents_tokens[i]
                num_sents = len(sents_tokens)
                new_steps.append(" ".join(steps_sents[i][:num_sents]))
            doc_str = " ".join(new_steps)
            return doc_str
        else:
            doc_str = " ".join(steps)
            return doc_str
        
        doc_str = " ".join(steps)
        return doc_str
    
    def _get_graph(self, key):
        safekey = self.key2safekey.get(key, None)
        graph_file_path = os.path.join(self.graph_dir, f"{safekey}.graph")
        if not safekey or not os.path.exists(graph_file_path):
            self.path_not_exist.append(key)
            # return None, None if self.use_perturbation else None
            if self.use_perturbation:
                return None, None
            else:
                return None
        
        graph_info = extract_graph_format(graph_file_path, self.max_node_num)
        if self.use_perturbation:
            perturbation_graph_info = perturb_graph_by_rate(graph_info, self.perturbation_rate)
            return graph_info, perturbation_graph_info
        else:
            return graph_info


    def _get_query(self, item):
        """
        Get the query string.
        Args:
            item: a single sample from the dataset
        """
        question, operations = item["question"], item["rewrite"]
        query_str = f"{question} {operations}"
        return query_str
    
    
class DocGraphPairsRobust():
    def __init__(self, queries_path: str, corpus: Dict, graph_dir: str, max_node_num: int=50) -> None:
        """
        Args:
            queries_path: 数据集路径
            corpus: 文档语料库
            negative_per_item: 每个查询采样的负样本数
        """
        super().__init__()
        from transformers import BertTokenizer
        self.perturbation_rate = 0.4

        self.doc_cache = json.load(open("mix_query/doc_cache.json", encoding="utf-8"))
        self.remove_n, self.n_count = 0, 0
        self.tokenizer: BertTokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        self.max_node_num = max_node_num
        self.dataset = json.load(open(queries_path, encoding="utf-8"))
        self.corpus = corpus
        self.key2safekey = json.load(open(os.path.join(graph_dir, "key2safe_key.json"), encoding="utf-8"))
        self.graph_dir = graph_dir
        exist_key = {}
        self.doc_graph_pairs = []
        self.query2dockey = []
        self.dockey2pairsindex = {}

        self.path_not_exist = []
        self.graph_extraction_error = []
        print(f"Loading documents and graph....")
        for i, item in enumerate(tqdm(self.dataset)):
            query = self._get_query(item)
            valid_keys = []
            pos_key = f"{item['title']}-{item['method']}"
            negative_keys = [f"{info['title']}-{info['method']}" for info in item["negative"]]
            if not exist_key.get(pos_key):
                res = self._insert_pair(pos_key)
                if res:
                    exist_key[pos_key] = True
                    valid_keys.append(pos_key)
            else:
                valid_keys.append(pos_key)
            
            for neg_key in negative_keys:
                if not exist_key.get(neg_key):
                    res = self._insert_pair(neg_key)
                    if res:
                        exist_key[neg_key] = True
                        valid_keys.append(neg_key)
                else:
                    valid_keys.append(neg_key)
            
            self.query2dockey.append((query, valid_keys))
        
        print(f"Valid doc_graph_pairs num: {len(self.doc_graph_pairs)}")
        # json.dump(self.doc_cache, open("mix_query/doc_cache.json", mode="w", encoding="utf-8"), indent=2)
        
    
    def get_sub_queries(self, query_path):
        """
        Given the train/test query file path, return query2dockey subset for these queries.
        """
        data = json.load(open(query_path, encoding="utf-8"))
        result = []
        for item in data:
            query = self._get_query(item)
            for t in self.query2dockey:
                if query == t[0]:
                    result.append(t)
                    break
        return result
    
    
    def _insert_pair(self, key):
        if key in self.doc_cache:
            doc = self.doc_cache[key]
        else:
            doc = self._get_doc(key)
            self.doc_cache[key] = doc
        graph_info = self._get_graph(key)
        if doc and graph_info:
            self.doc_graph_pairs.append((doc, graph_info))
            self.dockey2pairsindex[key] = len(self.doc_graph_pairs) - 1
            return True
        return False
    
    def _get_doc(self, key):
        """
        Get the document string. Manually concatenated; key is `title-method`.
        Args:
            key: concatenation of title and method
        """
        doc = self.corpus[key]
        title, method, summary, steps = doc["title"], doc["method"], doc["summary"], doc["steps"]

        steps_sents = [sent_tokenize(step) for step in steps]
        steps_sents_tokens = []
        total_length = 0
        for sents in steps_sents:
            sents_tokens = []
            for sent in sents:
                tokens = self.tokenizer.encode_plus(sent, padding=False, add_special_tokens=False)
                total_length += len(tokens.input_ids)
                sents_tokens.append(tokens)
            
            steps_sents_tokens.append(sents_tokens)

                
        if total_length > 512:
            # Remove n sentences from each step until total token length < 512
            steps_sents_tokens, remove_n = iterative_remove_sents(steps_sents_tokens, total_length)
            self.remove_n += remove_n
            self.n_count += 1
            
            new_steps = []
            for i, sents in enumerate(steps_sents):
                sents_tokens = steps_sents_tokens[i]
                num_sents = len(sents_tokens)
                new_steps.append(" ".join(steps_sents[i][:num_sents]))
            doc_str = " ".join(new_steps)
            return doc_str
        else:
            doc_str = " ".join(steps)
            return doc_str
        
        doc_str = " ".join(steps)
        return doc_str
    
    def _get_graph(self, key):
        safekey = self.key2safekey.get(key, None)
        graph_file_path = os.path.join(self.graph_dir, f"{safekey}.graph")
        if not safekey or not os.path.exists(graph_file_path):
            self.path_not_exist.append(key)
            return None
        
        graph_info = extract_graph_format(graph_file_path, self.max_node_num)
        if not graph_info:
            self.graph_extraction_error.append(key)
            return None
        
        graph_info = perturb_graph_by_rate(graph_info, self.perturbation_rate)
        return graph_info


    def _get_query(self, item):
        """
        Get the query string.
        Args:
            item: a single sample from the dataset
        """
        question, operations = item["question"], item["rewrite"]
        query_str = f"{question} {operations}"
        return query_str


def iterative_remove_sents(steps_sents_tokens, total_length):
    remove_n = 0
    cur_length = total_length
    change = True
    while cur_length > 512 and change:
        for i, sents_tokens in enumerate(steps_sents_tokens):
            change = False
            if len(sents_tokens) == 1:
                continue
            steps_sents_tokens[i] = sents_tokens[:-1]
            cur_length -= len(sents_tokens[-1].input_ids)
            change = True
            if cur_length < 512:
                break
        remove_n += 1
    
    return steps_sents_tokens, remove_n


def get_sep_pos(ids: torch.Tensor, sep_id): 
    result = []
    for item in ids:
        pos = torch.nonzero(item == sep_id).squeeze().tolist()
        if isinstance(pos, int):
            pos = [pos]
        result.append(pos)
    return result

def get_sep_embed(embed: torch.Tensor, sep_pos: list):
    sep_embed, max_len = [], 0
    for i, pos in enumerate(sep_pos):
        max_len = max(max_len, len(pos))
        feat = embed[i, pos]
        sep_embed.append(feat)
        
    result = torch.zeros(embed.shape[0], max_len, embed.shape[2], device=embed.device)
    for i, se in enumerate(sep_embed):
        result[i, :len(sep_pos[i])] = se
        
    return result

def get_sep_last_output(output: torch.Tensor, sep_len: list):
    result = torch.zeros(output.shape[0], output.shape[2], device=output.device)
    for i, ind in enumerate(sep_len):
        result[i] = output[i, ind - 1]
        
    return result         

def get_step_tag(ids: torch.Tensor, sep_id, pad_id):
    tags = torch.zeros_like(ids, device=ids.device)
    for i in range(ids.shape[0]):
        tag = -1
        for j in range(ids.shape[1]):
            if ids[i, j] != sep_id:
                if ids[i, j] == pad_id:
                    tags[i, j] = -2
                else:
                    tags[i, j] = tag
            else:
                tag += 1
                tags[i, j] = tag
    return tags


def get_indices_tag(tags: torch.Tensor, indices: torch.Tensor):
    """
    tags: B_Q PER_Q L_D
    indices: B_Q PER_Q L_Q
    """
    result = torch.zeros_like(indices, device=indices.device)
    B_Q, PER_Q, L_Q = indices.shape
    for i in range(B_Q):
        for j in range(PER_Q):
            for k in range(L_Q):
                result[i, j, k] = tags[i, j, indices[i, j, k]]
    
    return result
    

def get_rank(score: torch.Tensor):
    indices = torch.argsort(score, dim=-1, descending=True)
    rank = torch.argsort(indices, dim=-1)
    return rank + 1


def cal_hits(positive_rank: torch.Tensor, milestones: List[int]) -> np.ndarray:
    """
    Compute hit@n.
    Args:
        positive_rank: rank of the positive example, shape: B_Q
        milestones: list of n values for hit@n
    """
    result = np.zeros(len(milestones))
    for i, milestone in enumerate(milestones):
        temp = positive_rank <= milestone
        result[i] = temp.sum()
    
    return result


def cal_rr(positive_rank: torch.Tensor, upper: int):
    rr = 1 / positive_rank
    rr[rr < 1 / upper] = 0
    rr = rr.sum(-1).cpu().numpy()
    return rr


def cal_ndcg(rank_result: torch.Tensor, n=5):
    import numpy as np
    rank_result = rank_result.cpu().numpy()
    dcg = np.where(rank_result <= n, 1 / np.log2(rank_result + 1), 0)
    idcg = 1.0  # IDCG=1 when the relevant document is single document
    ndcg = dcg / idcg
                
    return np.sum(ndcg)


def get_corpus(corpus_path: str):
    """
    Load and build the document corpus dictionary.
    """
    corpus = json.load(open(corpus_path, encoding="utf-8"))
    result = {}
    for article in corpus:
        title, summary = article["title"], article["summary"]
        for sec in article["sections"]:
            method = sec["method"]
            steps = sec["steps"]
            item = {"title": title, "method": method, "summary": summary, "steps": steps}
            result[f"{title}-{method}"] = item

    return result


if __name__ == "__main__":
    pass
