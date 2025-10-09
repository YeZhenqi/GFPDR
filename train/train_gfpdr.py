import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
import random
import json
import torch.backends.cudnn
from typing import Tuple, Dict
from typing import Dict, List
from torch.optim.adamw import AdamW
from torch.nn.parallel import DataParallel
import torch.nn as nn
from argparse import ArgumentParser
from tqdm import tqdm
import wandb
from datetime import datetime
from transformers.models.bert import BertConfig
from models.gfpdr import *
from train.utils import *
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import LinearLR
from torch_geometric import seed_everything

# init seed
def set_seed(seed): 
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    seed_everything(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

class RetrievalDataset(Dataset):
    def __init__(self, doc_graph_pairs, query2dockey, dockey2pairsindex, neg_per_query, use_perturbation=False) -> None:
        """
        Args:
        query2dockey中的doc key一定存在图结构
        """
        super().__init__()
        self.doc_graph_pairs = doc_graph_pairs
        self.query2dockey: List[Tuple] = query2dockey
        self.dockey2pairsindex: Dict = dockey2pairsindex
        self.neg_per_query = neg_per_query
        self.top_neg = 5
        self.use_perturbation = use_perturbation
        
    def _insert_data(self, key, graph_list, perturbation_graph_list):
        index = self.dockey2pairsindex.get(key)
        pair = self.doc_graph_pairs[index]
        if self.use_perturbation:
            pos_doc, pos_graph_info, perturbation_pos_graph_info = pair
            perturbation_data = self._wrap_graph(pos_doc, perturbation_pos_graph_info)
            perturbation_graph_list.append(perturbation_data)
        else:
            pos_doc, pos_graph_info = pair        
        data = self._wrap_graph(pos_doc, pos_graph_info)
        graph_list.append(data)
        return graph_list, perturbation_graph_list
    
    def __getitem__(self, index):
        """
        """
        query, keys = self.query2dockey[index]
        graph_list, perturbation_graph_list = [], []
        pos_key, *neg_keys = keys
        graph_list, perturbation_graph_list = self._insert_data(pos_key, graph_list, perturbation_graph_list)

        if self.neg_per_query <= self.top_neg:
            selected_keys = random.sample(neg_keys[:self.top_neg], self.neg_per_query)
            for key in selected_keys:
                graph_list, perturbation_graph_list = self._insert_data(key, graph_list, perturbation_graph_list)
        else:
            selected_keys = neg_keys[:self.neg_per_query]
            if len(selected_keys) != self.neg_per_query:
                selected_keys += neg_keys[:self.neg_per_query - len(selected_keys)]
            for key in selected_keys:
                graph_list, perturbation_graph_list = self._insert_data(key, graph_list, perturbation_graph_list)
            
        graph = self._merge_graph(graph_list)
        if self.use_perturbation:
            perturbation_graph = self._merge_graph(perturbation_graph_list)
            return query, graph, perturbation_graph
        else:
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


def train(model: GFPDR, train_dataloader, dev_dataloader, args, test_dataloader=None, load_checkpoint=None):
    start_epoch = 0
    optimizer = AdamW(params=model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=10000)
    
    if load_checkpoint:
        optimizer.load_state_dict(load_checkpoint["optimizer_state_dict"])
        if load_checkpoint.get("epoch"):
            start_epoch = load_checkpoint["epoch"] + 1
        if load_checkpoint.get("scaler") and args.use_amp:
            scaler.load_state_dict(load_checkpoint["scaler"])
        print(f"Loading training info:\nstart_epoch: {start_epoch}")
        
    # if torch.cuda.device_count() > 1:
    #     print(f"Using {torch.cuda.device_count()} devices to train...")
    #     model = DataParallel(model)
        
    model.to(args.device)
    
    train_loss = 0
    train_loss_mu = 0.999
    total_step, best_hit_1, best_epoch, best_eval_result, best_mrr = 0, 0., -1, [], 0
    for e in tqdm(range(start_epoch, args.epochs)):
        # train
        model.to(args.device)
        model.train()
        for cur_idx, batch in enumerate(tqdm(train_dataloader, desc="Training")):
            if args.eval_interval != -1 and total_step != 0 and total_step % args.eval_interval == 0:
                # test
                dist.barrier()
                torch.cuda.empty_cache()
                model.eval()
                eval_result = np.zeros(len(args.milestones))
                eval_mrr = 0
                amount = 0
                with torch.no_grad(), torch.cuda.amp.autocast(enabled=args.use_amp): 
                    for i, b in enumerate(tqdm(dev_dataloader, desc="Evaluating")):
                        output = model.forward(b)  # B_Q PER_Q
                        score = output.batch_score_all
                        rank = get_rank(score)  # B_Q PER_Q
                        positive_rank = rank[:, 0]  # B_Q
                        hits = cal_hits(positive_rank, args.milestones)
                        rr = cal_rr(positive_rank, 10)
                        eval_result += hits
                        eval_mrr += rr
                        amount += positive_rank.shape[0]
                        
                if dist.get_rank() == 0:
                    eval_result /= amount
                    eval_mrr /= amount
                    for i, milestone in enumerate(args.milestones):
                        print(f"Hit@{milestone}:\t{eval_result[i]}")
                        if args.use_wandb:
                            wandb.log({f"Hit@{milestone}": eval_result[i]})
                    print(f"MRR:\t{eval_mrr}")
                    if args.use_wandb:
                        wandb.log({f"MRR": eval_mrr})
                    if eval_mrr > best_mrr:
                        best_mrr = eval_mrr
                        best_epoch = e
                        best_eval_result = eval_result
                        torch.save({"model_state_dict": model.state_dict()}, os.path.join(args.checkpoint_save_path, "best_model.pth"))
                
                torch.cuda.empty_cache()
                model.train()
            
            with torch.cuda.amp.autocast(enabled=args.use_amp):
                output = model.forward(batch)  # B_Q PER_Q
                loss = output.loss
            
            loss = loss / args.grad_accumulate_step
            train_loss = output.loss_all.mean() if train_loss is None else train_loss
            train_loss = train_loss_mu * train_loss + (1 - train_loss_mu) * output.loss_all.mean()
            if args.use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if args.use_wandb and dist.get_rank() == 0:
                wandb.log({"train_loss": output.loss_all.mean(), "mu_train_loss": train_loss})
                
            total_step += 1
            
            if total_step % args.grad_accumulate_step == 0:
                if args.use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                    
                optimizer.zero_grad()  
                scheduler.step()   
            if total_step % 250 == 0:
                print(output)
                
    if dist.get_rank() == 0:
        print(f"Best eval result in epoch {best_epoch}.")
        for i, milestone in enumerate(args.milestones):
            print(f"Hit@{milestone}:\t{best_eval_result[i]}")
        print(f"MRR:\t{best_mrr}")
    
    if test_dataloader:
        dist.barrier()
        torch.cuda.empty_cache()
        model.eval()
        eval_result = np.zeros(len(args.milestones))
        eval_mrr = 0
        amount = 0
        with torch.no_grad(): 
            for i, b in enumerate(tqdm(test_dataloader, desc="Evaluating")):
                output = model.forward(b)  # B_Q PER_Q
                score = output.batch_score_all
                rank = get_rank(score)  # B_Q PER_Q
                positive_rank = rank[:, 0]  # B_Q
                hits = cal_hits(positive_rank, args.milestones)
                rr = cal_rr(positive_rank, 10)
                eval_result += hits
                eval_mrr += rr
                amount += positive_rank.shape[0]

        if dist.get_rank() == 0:
            eval_result /= amount
            eval_mrr /= amount
            print(f"testset evaluation...")
            for i, milestone in enumerate(args.milestones):
                print(f"Hit@{milestone}:\t{eval_result[i]}")
            print(f"MRR:\t{eval_mrr}")
    
def main():
    parser = ArgumentParser()
    parser.add_argument('--local-rank', type=int, default=0)
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--graph_dir", type=str, required=True)
    parser.add_argument("--trainset_path", type=str, required=True)
    parser.add_argument("--devset_path", default=None, type=str)
    parser.add_argument("--testset_path", type=str, required=True)
    parser.add_argument("--train_negative_per_sample", default=4, type=int)
    parser.add_argument("--eval_negative_per_sample", default=9, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--epochs", default=5, type=int)
    parser.add_argument("--train_batch_size_per_gpu", default=4, type=int)
    parser.add_argument("--eval_batch_size_per_gpu", default=4, type=int)
    parser.add_argument("--grad_accumulate_step", default=1, type=int)
    parser.add_argument("--eval_interval", type=int, default=-1)
    parser.add_argument("--milestones", default=[1, 5, 10], type=int, nargs="+")
    parser.add_argument("--checkpoint_save_path", default=None, type=str)
    parser.add_argument("--checkpoint_file", default="", type=str)
    parser.add_argument("--ckpt_epoch_interval", default=1000, type=int)
    parser.add_argument("--debug", default=False, type=bool)
    parser.add_argument("--model_name", type=str, default="model")
    parser.add_argument("--use_wandb", default=False, type=bool)
    parser.add_argument("--retriever_backbone_path", type=str, default="colbertv2-base")
    parser.add_argument("--use_perturbation", default=False, type=bool)
    parser.add_argument("--use_gdm", default=False, type=bool)
    parser.add_argument("--perturbation_rate", default=0.2, type=float)
    
    parser.add_argument("--heads", default=4, type=int)
    parser.add_argument("--num_query_tokens", default=32, type=int)
    parser.add_argument("--cross_attention_freq", default=2, type=int)
    parser.add_argument("--embed_dim", default=256, type=int)
    parser.add_argument("--max_node_num", default=45, type=int)
    parser.add_argument("--gnn_layers", default=2, type=int)
    parser.add_argument("--freeze_gnn", default=False, type=bool)
    parser.add_argument("--max_txt_len", default=400, type=int)
    
    parser.add_argument("--use_amp", default=False, type=bool)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    dist.init_process_group(backend='nccl', init_method='env://')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    args.device = f"cuda:{local_rank}"
    # args.device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed)
    
    if args.debug and dist.get_rank() == 0:
        import debugpy
        print("Waiting for debug...")
        debugpy.listen(('127.0.0.1', 5678)); debugpy.wait_for_client()
    
    if args.use_wandb and dist.get_rank() == 0:
        wandb_config = vars(args)
        wandb.init(project="procedure_retrieval", config=wandb_config, name=args.model_name)
    
    if args.checkpoint_save_path is not None:
        current_time = datetime.now()
        format_time = current_time.strftime("%m-%d-%H-%M")
        args.checkpoint_save_path = os.path.join(args.checkpoint_save_path, f"{args.model_name}_{format_time}")
        os.makedirs(args.checkpoint_save_path, exist_ok=True)
        
        # 保存args
        args_dict = vars(args)
        with open(os.path.join(args.checkpoint_save_path, "args.json"), 'w') as f:
            json.dump(args_dict, f, indent=2)
    else:
        print("No checkpoint save dir...")
        
    load_checkpoint = None
    model = GFPDR(
        args.heads, 
        num_query_tokens=args.num_query_tokens,
        cross_attention_freq=args.cross_attention_freq,
        embed_dim=args.embed_dim,
        device=args.device,
        gnn_layers=args.gnn_layers,
        max_txt_len=args.max_txt_len,
        retriever_backbone_path=args.retriever_backbone_path,
        encoder_model_path=args.retriever_backbone_path,
        use_perturbation=args.use_perturbation,
        use_gdm=args.use_gdm
    )
    if dist.get_rank() == 0:
        if args.checkpoint_file: 
            model.from_pretrain(args.checkpoint_file)
            load_checkpoint = torch.load(args.checkpoint_file)
        else:
            print("No first stage model weights load....")
            
    print(f"args.freeze_gnn: {args.freeze_gnn}")
    if args.freeze_gnn:
        for name, param in model.named_parameters():
            if name.startswith("gnn"):
                param.requires_grad = False
    else:
        print("Do not freeze gnn")
    model = model.to(args.device)
    model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
    
    corpus = get_corpus(args.corpus_path)
    DGP = DocGraphPairs(
        args.dataset_path,
        corpus,
        args.graph_dir,
        args.max_node_num,
        use_perturbation=args.use_perturbation,
        perturbation_rate=args.perturbation_rate,        
    )
    pairs = DGP.doc_graph_pairs
    dockey2pairsindex = DGP.dockey2pairsindex
    train_query2dockey = DGP.get_sub_queries(args.trainset_path)
    dev_query2dockey = DGP.get_sub_queries(args.devset_path)
    test_query2dockey = DGP.get_sub_queries(args.testset_path)
    trainset = RetrievalDataset(pairs, 
                                train_query2dockey, 
                                dockey2pairsindex,
                                args.train_negative_per_sample,
                                use_perturbation=args.use_perturbation,
                                )
    devset = RetrievalDataset(pairs, 
                              dev_query2dockey, 
                              dockey2pairsindex,
                              args.eval_negative_per_sample,
                              use_perturbation=args.use_perturbation
                              )
    testset = RetrievalDataset(pairs, 
                               test_query2dockey, 
                               dockey2pairsindex,
                               args.eval_negative_per_sample,
                               use_perturbation=args.use_perturbation,  
                               )
    
    train_sampler = torch.utils.data.distributed.DistributedSampler(trainset)
    dev_sampler = torch.utils.data.distributed.DistributedSampler(devset, shuffle=False)
    test_sampler = torch.utils.data.distributed.DistributedSampler(testset, shuffle=False)
    train_dataloader = DataLoader(trainset, batch_size=args.train_batch_size_per_gpu, sampler=train_sampler)
    dev_dataloader = DataLoader(devset, batch_size=args.eval_batch_size_per_gpu, sampler=dev_sampler)
    test_dataloader = DataLoader(testset, batch_size=args.eval_batch_size_per_gpu, sampler=test_sampler)


    train(model, train_dataloader, test_dataloader, args, test_dataloader, load_checkpoint)
    del model  # Release the model to free up memory
    

if __name__ == "__main__":
    main()

