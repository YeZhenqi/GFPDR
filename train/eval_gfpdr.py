import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import random
import os
import json
import torch.backends.cudnn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List
import torch.nn as nn
from tqdm import tqdm
from nltk import sent_tokenize
from models.gfpdr import *
from train.utils import *
from typing import Tuple
import torch.profiler

class Args:
    def __init__(self, **entries):
        self.__dict__.update(entries)


ranklist = []
def evaluate(model, test_dataloader, args):
    eval_result = np.zeros(len(args.milestones) + 3)
    counter = 0
    with torch.no_grad(): 
        for i, batch in enumerate(tqdm(test_dataloader, desc="Evaluating")):
            output = model.forward(batch)  # B_Q PER_Q
            
            score = output.batch_score_all
            rank = get_rank(score)  # B_Q PER_Q
            positive_rank = rank[:, 0]  # B_Q
            hits = cal_hits(positive_rank, args.milestones)
            rr = cal_rr(positive_rank, upper=10)
            rr5 = cal_rr(positive_rank, upper=5)
            ndcg = cal_ndcg(positive_rank, n=3)
            eval_result[:len(args.milestones)] += hits
            eval_result[-3] += rr
            eval_result[-2] += rr5
            eval_result[-1] += ndcg

            ranklist.append(rank.squeeze().tolist())
            counter += 1
            
    eval_result /= counter
    return eval_result.tolist()


class EvalRetrievalDataset(Dataset):
    def __init__(self, doc_graph_pairs, query2dockey, dockey2pairsindex, neg_per_query) -> None:
        """
        Args:
        """
        super().__init__()
        self.doc_graph_pairs = doc_graph_pairs
        self.query2dockey: List[Tuple] = query2dockey
        self.dockey2pairsindex: Dict = dockey2pairsindex
        self.neg_per_query = neg_per_query
        self.count = 0
    
    def __getitem__(self, index):
        """
        """
        query, keys = self.query2dockey[index]
        graph_list = []
        pos_key, *neg_keys = keys
        index = self.dockey2pairsindex.get(pos_key)
        pos_doc, pos_graph_info, _ = self.doc_graph_pairs[index]
        data = self._wrap_graph(pos_doc, pos_graph_info)
        graph_list.append(data)
        for key in neg_keys[:self.neg_per_query]:
            index = self.dockey2pairsindex.get(key)
            neg_doc, neg_graph_info, _ = self.doc_graph_pairs[index]
            data = self._wrap_graph(neg_doc, neg_graph_info)
            graph_list.append(data)
        
        self.count += max(0, 50 - len(graph_list))
        graph = self._merge_graph(graph_list)
        return query, graph, graph
        
    def __len__(self):
        return len(self.query2dockey)    
    
    def _wrap_graph(self, doc, graph_info):
        node_texts, edge_texts, edge_index = graph_info
        edge_index = torch.tensor(edge_index, dtype=torch.long).T
        data = Data(x=node_texts, edge_attr=edge_texts, edge_index=edge_index)
        data.doc = [doc]
        data.graph_node_num = [len(node_texts)]
        return data
    
    def _merge_graph(self, graphs: List[Data]):
        graph = graphs[0]
        for g in graphs[1:]:
            graph = self._merge(graph, g)
        return graph
        
    def _merge(self, graph1: Data, graph2: Data):
        x = graph1.x + graph2.x
        edge_attr = graph1.edge_attr + graph2.edge_attr
        edge_index2 = graph2.edge_index + len(graph1.x)
        edge_index = torch.cat([graph1.edge_index, edge_index2], dim=-1)
        doc = graph1.doc + graph2.doc
        graph_node_num = graph1.graph_node_num + graph2.graph_node_num
        g = Data(x=x, edge_attr=edge_attr, edge_index=edge_index)
        g.doc = doc
        g.graph_node_num = graph_node_num
        return g


used_params = set()


if __name__ == "__main__":
    import debugpy
    # print("Waiting for debug...")
    # debugpy.listen(('127.0.0.1', 5678)); debugpy.wait_for_client()
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--path", type=str, required=False, default="")
    args = parser.parse_args()
    if args.path != "":
        # 找到这个path，真实的folder名可能多一个时间戳
        if os.path.exists(args.path):
            args.path = args.path
        else:
            dirname, folder = os.path.split(args.path)
            folders = os.listdir(dirname)
            for f in folders:
                if folder in f:
                    args.path = os.path.join(dirname, f)
                    break
        paths = [args.path]
    else:
        paths = [
            "checkpoints_emnlp/Graphtriever_ss_check_shared_encoder_roberta_perturbation0.3_fixed_32_05-10-16-03",
        ]
    record = {}
    for i, path in enumerate(tqdm(paths)):
        args = json.load(open(os.path.join(path, "args.json")))
        args = Args(**args)
        corpus = get_corpus(args.corpus_path)
        args.dataset_path = "mix_query/query_50neg.json"
        args.testset_path = "mix_query/query_50neg.test.json"
        DGP = DocGraphPairs(
            args.dataset_path,
            corpus,
            args.graph_dir,
            -1,     
        )
        pairs = DGP.doc_graph_pairs
        dockey2pairsindex = DGP.dockey2pairsindex
        test_query2dockey = DGP.get_sub_queries(args.testset_path)
        testset = EvalRetrievalDataset(pairs, 
                                       test_query2dockey, 
                                       dockey2pairsindex,
                                       neg_per_query=49
                                       )
        test_dataloader = DataLoader(testset, batch_size=1, shuffle=False)
        
        load_checkpoint = None
        args.device = "cuda:0"
        if "retriever_backbone_path" in dir(args):
            retriever_backbone_path = args.retriever_backbone_path
        else:
            retriever_backbone_path = "colbertv2-base"
        model = GFPDR(
            args.heads, 
            num_query_tokens=args.num_query_tokens,
            cross_attention_freq=args.cross_attention_freq,
            embed_dim=args.embed_dim,
            device=args.device,
            gnn_layers=args.gnn_layers,
            max_txt_len=512,
            retriever_backbone_path=retriever_backbone_path,
            test_mode=True,
            encoder_model_path=args.retriever_backbone_path,
        )
        model.from_pretrain(os.path.join(path, "best_model.pth"))
        model = model.to("cuda:0")
        
        result = evaluate(model, test_dataloader, args)
        record[path] = result
        json.dump(record, open(os.path.join(path, "eval_result.json"), mode="w", encoding="utf-8"), indent=2)
        
