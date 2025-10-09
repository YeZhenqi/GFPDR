import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from transformers import BertModel, BertTokenizer, BertConfig, RobertaModel, RobertaTokenizer, RobertaConfig
from torch_geometric.data import Data, DataLoader
from typing import List, Union
import torch.distributed as dist 
from models.Qformer import BertLMHeadModel
from models.model_utils import *
from torch_geometric.nn import DataParallel
import os
import string
from fvcore.nn import FlopCountAnalysis



class EAGAT(nn.Module):
    def __init__(self, heads, encoder_model_path="./bert-base-uncased", layers=2, model=None):
        super(EAGAT, self).__init__()
        if model is not None:
            self.bert = model
        else:
            self.bert = BertModel.from_pretrained(encoder_model_path)
        
        if "roberta" in encoder_model_path:
            self.tokenizer = RobertaTokenizer.from_pretrained(encoder_model_path)
            self.config = RobertaConfig.from_pretrained(encoder_model_path)
        else:
            self.tokenizer = BertTokenizer.from_pretrained(encoder_model_path)
            self.config = BertConfig.from_pretrained(encoder_model_path)
            
        self.out_channels = self.config.hidden_size // heads
        self.hidden_size = self.config.hidden_size
        self.gat_layer = nn.ModuleList([GATConv((self.hidden_size, self.hidden_size), self.out_channels, heads=heads, concat=True, edge_dim=self.hidden_size) for _ in range(layers)]) 


    def forward(self, 
                node_texts: Union[List[str], List[List[str]]],
                edge_texts: Union[List[str], List[List[str]]], 
                edge_index: torch.Tensor):
        """
        TODO: 修改
        node_texts (Union[List[str], List[List[str]]] N_NODE / B * NODE_PER_GRAPH): e.g. ["start", "check condition", "execute step", "end"]  每个图的节点数不需要一样
        edge_texts (Union[List[str], List[List[str]]] N_EDGE / B * EDGE_PER_GRAPH): e.g. ["if condition met", "if not met", "proceed to next"]  每个图的边数不需要一样
        edge_index (torch.Tensor[2 * N_EDGE]): dim0: src_node; dim1: dst_node   和edge_texts一一对应 
        """
        # TOTAL_NODE = B * NODE_PER_GRAPH
        # TOTAL_EDGE = B * EDGE_PER_GRAPH
        x = self.encode_texts(node_texts)  # TOTAL_NODE * H
        edge_attr = self.encode_texts(edge_texts)  # TOTAL_EDGE * H
        for gat in self.gat_layer[:-1]:
            x = F.relu(gat(x, edge_index, edge_attr))
        x = self.gat_layer[-1](x, edge_index, edge_attr)  # TOTAL_NODE * H
        return x  # H_NODE * H

    def encode_texts(self, texts):
        if isinstance(texts[0], list):
            cls_embedding = []
            for ts in texts:
                inputs = self.tokenizer(ts, return_tensors="pt", padding=True, truncation=True, max_length=64)
                inputs = inputs.to(self.bert.device)
                outputs = self.bert(**inputs)
                cls_emb = outputs.last_hidden_state[:, 0, :]  # 提取 CLS token
                cls_embedding.append(cls_emb)
            cls_embedding = torch.cat(cls_embedding, dim=0)
        else:
            inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=64)
            inputs = inputs.to(self.bert.device)
            outputs = self.bert(**inputs)
            cls_embedding = outputs.last_hidden_state[:, 0, :]  # 提取 CLS token
        return cls_embedding
    

class GFPDR(nn.Module):
    def __init__(self, 
                graph_heads, 
                retriever_backbone_path="./bert-base-uncased", 
                device="cuda",
                num_query_tokens=32,
                cross_attention_freq=2,
                embed_dim=256,
                max_txt_len=400,
                max_query_len=300,
                encoder_model_path="./bert-base-uncased",
                gnn_layers=2,
                use_perturbation=False,
                use_gdm=False,
                test_mode=False):
        super(GFPDR, self).__init__()
        self.use_perturbation = use_perturbation
        self.use_gdm = use_gdm
        self.max_txt_len = max_txt_len
        self.test_mode = test_mode
        self.device=device
        self.max_query_len = max_query_len
        self.num_query_tokens = num_query_tokens
        if "roberta" in retriever_backbone_path:
            self.config = RobertaConfig.from_pretrained(retriever_backbone_path)
        else:
            self.config = BertConfig.from_pretrained(retriever_backbone_path)
        
        self.tokenizer: BertTokenizer = self.init_tokenizer(retriever_backbone_path)
        self.qformer, self.query_tokens = self.init_Qformer(num_query_tokens, self.config.hidden_size, retriever_backbone_path, cross_attention_freq)
        self.qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.qformer.state_dict()
        for name, param in self.qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])
                
        # self.gnn = EAGAT(graph_heads, encoder_model_path, gnn_layers)
        self.gnn = EAGAT(graph_heads, encoder_model_path, gnn_layers, self.qformer.bert)
            
        self.gnn_proj = nn.Linear(self.qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.qformer.config.hidden_size, embed_dim)

        self.cls_head = nn.Linear(self.qformer.config.hidden_size, 2)

        self.temp = nn.Parameter(0.07 * torch.ones([]))
        
        self.query_encoder = BertLMHeadModel.from_pretrained(
            retriever_backbone_path, config=self.config
        )
        self.pad_token = self.tokenizer.pad_token_id
        self.skiplist = {w: True
                            for symbol in string.punctuation
                            for w in [symbol, self.tokenizer.encode(symbol, add_special_tokens=False)[0]]}
        
    
    def forward(self, samples: Data):
        return self.forward_inference(samples)
        
    def forward_inference(self, samples: Data):
        """
        进行检索时的forward, query=samples.query 文本查询
        query_tokens: Qformer中加入的query tokens
        """
        if len(samples) == 3:
            query, graph_info, perturbation_graph_info = samples
        else: 
            query, graph_info = samples
        graph_info = graph_info.to(self.device)
        doc = graph_info.doc
        doc = flatten_list(doc)
        graph_node_num = graph_info.graph_node_num
        graph_node_num = flatten_list(graph_node_num)
        bs = len(doc)
        max_node_num = max(graph_node_num)
        # print(f"{dist.get_rank()}: {max_node_num}")

        gnn_embeds = self.gnn(graph_info.x, graph_info.edge_attr, graph_info.edge_index)  # TOTAL_NODE * HIDDEN
        gnn_pad_embeds = torch.zeros(bs, max_node_num, gnn_embeds.shape[-1], dtype=gnn_embeds.dtype).to(gnn_embeds.device)  # bs * max_node_num * HIDDEN
        gnn_atts = torch.zeros(bs, max_node_num, dtype=torch.long).to(gnn_embeds.device)  # bs * max_node_num
        
        # 拓展gnn_embeds
        ptr = 0
        for i in range(bs):
            j = graph_node_num[i]
            gnn_pad_embeds[i, :j] = gnn_embeds[ptr: ptr + j]
            gnn_atts[i, :j] = torch.ones(j, dtype=torch.long).to(gnn_embeds.device)
            ptr += j
        gnn_embeds = gnn_pad_embeds
        
        query_tokens = self.query_tokens.expand(gnn_embeds.shape[0], -1, -1)
        query_mask = torch.ones(query_tokens.shape[:-1], dtype=torch.long).to(gnn_embeds.device)

        doc_tokens = self.tokenizer(
            doc,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.device)
        doc_attention_mask = torch.cat([query_mask, doc_tokens.attention_mask], dim=-1)
        doc_output = self.qformer.bert(
            doc_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=doc_attention_mask,
            encoder_hidden_states=gnn_embeds,
            encoder_attention_mask=gnn_atts,
            return_dict=True,
        )
        
        q_tokens = self.tokenizer(
            query,
            padding="max_length",
            truncation=True,
            max_length=self.max_query_len,
            add_special_tokens=False,
            return_tensors="pt",  
        ).to(self.device)
        q_output = self.query_encoder.bert(
            q_tokens.input_ids,
            attention_mask=q_tokens.attention_mask,
            return_dict=True,
        )
        
        q_embeds = q_output.last_hidden_state.contiguous()  # B_QUERY * L * OH
        q_mask = torch.tensor(self.mask(q_tokens.input_ids, skiplist=[]), device=self.device).unsqueeze(2).float()
        q_embeds = q_embeds * q_mask
        q_embeds = torch.nn.functional.normalize(q_embeds, p=2, dim=2)
        
        qformer_query_embeds = doc_output.last_hidden_state.contiguous()  # B_DOC * QLEN * OH
        qformer_mask = torch.tensor(self.mask(doc_tokens.input_ids, skiplist=self.skiplist), device=self.device).unsqueeze(2).float()
        qformer_mask = torch.cat([query_mask.unsqueeze(2).float(), qformer_mask], dim=1)
        qformer_query_embeds = qformer_query_embeds * qformer_mask
        qformer_query_embeds = F.normalize(qformer_query_embeds, p=2, dim=-1)
        qformer_mask = qformer_mask.bool()
        
        DOC_PER_QUERY = qformer_query_embeds.shape[0] // q_embeds.shape[0]
        query_duplicated = q_embeds.repeat_interleave(DOC_PER_QUERY, dim=0).contiguous()
        
        scores = qformer_query_embeds @ query_duplicated.to(dtype=qformer_query_embeds.dtype).permute(0, 2, 1)
        scores = colbert_score_reduce(scores, qformer_mask)
        scores = scores.view(-1, DOC_PER_QUERY)
        labels = torch.zeros(scores.shape[0], dtype=torch.long, device=self.device)
        loss = nn.CrossEntropyLoss()(scores, labels)
        
        # cal flops
        # from copy import deepcopy
        # flops = FlopCountAnalysis(self.query_flops, (query, qformer_query_embeds, qformer_mask))
        # self.flops += flops.total()
        # # q_tokens_copy = deepcopy(q_tokens)
        # # self.query_flops(query, qformer_query_embeds, qformer_mask)
        # # self.flops = self.prof.get_total_flops()
        # print(f"get_flops: {self.flops}")
        # tflops = self.flops / 1e12
        # print(f"FLOPs: {tflops:.3f} TFLOPs")
        
        # ib_loss
        all_qformer_query_embeds = concat_all_gather(qformer_query_embeds)  # (N_DOC) * QLEN * HIDDEN
        all_qformer_mask = concat_all_gather(qformer_mask)
        all_query_embeds = concat_all_gather(q_embeds)
        ib_loss = self.compute_ib_loss(all_query_embeds, all_qformer_query_embeds, all_qformer_mask, DOC_PER_QUERY)
        
        # loss = loss + ib_loss
        batch_score_all = concat_all_gather(scores)
        loss_all = concat_all_gather(loss)
        
        if self.test_mode or not self.use_gdm:
            return InferenceOutput(
                loss=loss,
                loss_all=loss_all,
                ib_loss=ib_loss,
                batch_score=scores,
                batch_score_all=batch_score_all,
            )
            
        # return InferenceOutput(
        #     loss=loss,
        #     loss_all=loss_all,
        #     ib_loss=ib_loss,
        #     batch_score=scores,
        #     batch_score_all=batch_score_all,
        # )
        
        ###### Graph-Doc Match Loss ######
        QUERY_TOKENS_LEN = query_mask.shape[-1]
        if self.use_perturbation:
            perturbation_graph_info = perturbation_graph_info.to(self.device)
            perturbation_graph_node_num = perturbation_graph_info.graph_node_num
            perturbation_graph_node_num = flatten_list(perturbation_graph_node_num)
            perturbation_max_node_num = max(perturbation_graph_node_num)
            perturbation_gnn_embeds = self.gnn(perturbation_graph_info.x, perturbation_graph_info.edge_attr, perturbation_graph_info.edge_index)  # TOTAL_NODE * HIDDEN
            perturbation_gnn_pad_embeds = torch.zeros(bs, perturbation_max_node_num, perturbation_gnn_embeds.shape[-1], dtype=gnn_embeds.dtype).to(gnn_embeds.device)  # bs * max_node_num * HIDDEN
            perturbation_gnn_atts = torch.zeros(bs, perturbation_max_node_num, dtype=torch.long).to(gnn_embeds.device)  # bs * max_node_num
        
            # 拓展gnn_embeds
            ptr = 0
            for i in range(bs):
                j = perturbation_graph_node_num[i]
                perturbation_gnn_pad_embeds[i, :j] = perturbation_gnn_embeds[ptr: ptr + j]
                perturbation_gnn_atts[i, :j] = torch.ones(j, dtype=torch.long).to(gnn_embeds.device)
                ptr += j
            # gnn_atts = torch.ones(gnn_embeds.size()[:-1], dtype=torch.long).to(gnn_embeds.device)
            perturbation_gnn_embeds = perturbation_gnn_pad_embeds
            shuffle_gnn_embesds = perturbation_gnn_embeds
            shuffle_gnn_atts = perturbation_gnn_atts
        else:
            shuffle_gnn_embesds, shuffle_gnn_atts = shuffle([gnn_embeds.view(bs // DOC_PER_QUERY, DOC_PER_QUERY, max_node_num, -1), 
                                                            gnn_atts.view(bs // DOC_PER_QUERY, DOC_PER_QUERY, max_node_num)])
            shuffle_gnn_embesds, shuffle_gnn_atts = shuffle_gnn_embesds.view(bs, max_node_num, -1), shuffle_gnn_atts.view(bs, max_node_num)
            
        shuffle_doc_output = self.qformer.bert(
            doc_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=doc_attention_mask,
            encoder_hidden_states=shuffle_gnn_embesds,
            encoder_attention_mask=shuffle_gnn_atts,
            return_dict=True,
        )
        match_query_embeds = doc_output.last_hidden_state[:, :QUERY_TOKENS_LEN].contiguous()  # B QLEN H
        shuffle_query_embeds = shuffle_doc_output.last_hidden_state[:, :QUERY_TOKENS_LEN].contiguous()  # B QLEN H
        gdm_embeds = torch.cat([match_query_embeds, shuffle_query_embeds], dim=0)  # 2B QLEN H
        gdm_embeds = self.cls_head(gdm_embeds)  # 2B QLEN 2
        gdm_logits = gdm_embeds.mean(dim=1).squeeze()
        gdm_labels = torch.cat([torch.ones(bs, dtype=torch.long), torch.zeros(bs, dtype=torch.long)], dim=0).to(self.device)
        gdm_loss = F.cross_entropy(gdm_logits, gdm_labels)
        
        loss = loss + gdm_loss
        loss_all = concat_all_gather(loss)
        gdm_loss_all = concat_all_gather(gdm_loss)
                        
        return InferenceOutput(
            loss=loss,
            loss_all=loss_all,
            ib_loss=ib_loss,
            batch_score=scores,
            batch_score_all=batch_score_all,
            gdm_loss=gdm_loss,
            gdm_loss_all=gdm_loss_all
        )

    def init_Qformer(self, num_query_token, gnn_hidden, retriever_backbone_path, cross_attention_freq=2):
        if "roberta" in retriever_backbone_path:
            backbone_config: BertConfig = RobertaConfig.from_pretrained(retriever_backbone_path)
        else:
            backbone_config: BertConfig = BertConfig.from_pretrained(retriever_backbone_path)
        backbone_config.encoder_width = gnn_hidden
        # insert cross-attention layer every other block
        backbone_config.add_cross_attention = True
        backbone_config.cross_attention_freq = cross_attention_freq
        backbone_config.query_length = num_query_token
        Qformer = BertLMHeadModel.from_pretrained(
            retriever_backbone_path, config=backbone_config
        )
        query_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, backbone_config.hidden_size)
        )
        query_tokens.data.normal_(mean=0.0, std=backbone_config.initializer_range)
        return Qformer, query_tokens


    def init_tokenizer(self, retriever_backbone_path, truncation_side="right"):
        if "roberta" in retriever_backbone_path:
            tokenizer = RobertaTokenizer.from_pretrained(retriever_backbone_path, truncation_side=truncation_side)
        else:
            tokenizer = BertTokenizer.from_pretrained(retriever_backbone_path, truncation_side=truncation_side)
        return tokenizer
    
    def from_pretrain(self, model_path):
        print(f"Loading model parmeters from: {model_path}")
        load_checkpoint = torch.load(model_path)
        if load_checkpoint.get("model_state_dict"):
            new_state_dict = {}
            for k,v in load_checkpoint["model_state_dict"].items():
                if "module." in k:
                    new_state_dict[k.replace("module.", "")] = v
                else:
                    new_state_dict[k] = v
            self.load_state_dict(new_state_dict, strict=False)
        else:
            new_state_dict = {}
            for k,v in load_checkpoint.items():
                if "module." in k:
                    new_state_dict[k.replace("module.", "")] = v
                else:
                    new_state_dict[k] = v
            self.load_state_dict(new_state_dict, strict=False)


    def mask(self, input_ids, skiplist):
        mask = [[(x not in skiplist) and (x != self.pad_token) for x in d] for d in input_ids.cpu().tolist()]
        return mask
    
    
    def compute_ib_loss(self, Q, D, D_mask, nway):
        scores = (D.unsqueeze(0) @ Q.permute(0, 2, 1).unsqueeze(1)).flatten(0, 1)  # query-major unsqueeze

        scores = colbert_score_reduce(scores, D_mask.repeat(Q.size(0), 1, 1))

        # nway = D.shape[0] // Q.shape[0]
        all_except_self_negatives = [list(range(qidx*D.size(0), qidx*D.size(0) + nway*qidx+1)) +
                                    list(range(qidx*D.size(0) + nway * (qidx+1), qidx*D.size(0) + D.size(0)))
                                    for qidx in range(Q.size(0))]

        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
            rank = dist.get_rank()
        else:
            world_size = 1
            rank = 0
        qbs = Q.shape[0] // world_size
        

        scores = scores[flatten(all_except_self_negatives)]
        scores = scores.view(Q.size(0), -1)  # D.size(0) - self.colbert_config.nway + 1)
        labels = torch.arange(0, Q.size(0), device=scores.device) * (nway)

        scores = scores[qbs * rank: qbs * rank + qbs]
        labels = labels[qbs * rank: qbs * rank + qbs]
        return torch.nn.CrossEntropyLoss()(scores, labels)


if __name__ == "__main__":
    pass