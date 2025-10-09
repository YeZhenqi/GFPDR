from transformers.modeling_outputs import ModelOutput
from typing import Optional
import torch
from dataclasses import dataclass
import torch
import torch.distributed as dist
from nltk import sent_tokenize
from transformers import BertTokenizer
from typing import List
from transformers.file_utils import PaddingStrategy


def colbert_score_reduce(scores_padded: torch.Tensor, D_mask):
    D_padding = ~D_mask.view(scores_padded.size(0), scores_padded.size(1)).bool()
    scores_padded[D_padding] = -9999
    scores = scores_padded.max(1).values

    return scores.sum(-1)


def flatten(L):
    # return [x for y in L for x in y]

    result = []
    for _list in L:
        result += _list

    return result


def shuffle(tensors):
    if isinstance(tensors, torch.Tensor):
        tensors = [tensors]
    N, D = tensors[0].shape[:2]
    shuffled_tensors = [tensor.clone() for tensor in tensors]
    for i in range(N):
        # Current row
        while True:
            # Randomly generate a permutation index
            perm = torch.randperm(D)
            # Ensure there is no fixed point (no element stays in its original position)
            if not torch.any(perm == torch.arange(D)):
                for j, tensor in enumerate(shuffled_tensors):
                    shuffled_tensors[j][i] = tensors[j][i][perm]
                break
    return shuffled_tensors


class GatherLayer(torch.autograd.Function):
    """
    Gather tensors from all workers with support for backward propagation:
    This implementation does not cut the gradients as torch.distributed.all_gather does.
    """

    @staticmethod
    def forward(ctx, x):
        output = [
            torch.zeros_like(x) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        torch.distributed.all_reduce(all_gradients)
        return all_gradients[torch.distributed.get_rank()]
    

def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    # if use distributed training
    if not is_dist_avail_and_initialized():
        return tensor

    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    if tensors_gather[0].dim() == 0:
        output = torch.stack(tensors_gather)
    else:
        output = torch.cat(tensors_gather, dim=0)
    return output


def all_gather_with_grad(tensors):
    """
    Performs all_gather operation on the provided tensors.
    Graph remains connected for backward grad computation.
    """
    # Queue the gathered tensors
    world_size = torch.distributed.get_world_size()
    # There is no need for reduction in the single-proc case
    if world_size == 1:
        return tensors

    # tensor_all = GatherLayer.apply(tensors)
    tensor_all = GatherLayer.apply(tensors)

    return torch.cat(tensor_all, dim=0)


@dataclass
class Output(ModelOutput):
    # some finetuned models (e.g. BlipVQA) do not compute similarity, thus optional.
    loss: Optional[torch.FloatTensor] = None
    
    loss_all: Optional[torch.FloatTensor] = None

    loss_itc: Optional[torch.FloatTensor] = None

    loss_itm: Optional[torch.FloatTensor] = None


@dataclass
class InferenceOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    
    ib_loss: Optional[torch.FloatTensor] = None
    
    loss_all: Optional[torch.FloatTensor] = None
    
    score: Optional[torch.FloatTensor] = None
    
    score_all: Optional[torch.FloatTensor] = None
    
    batch_score: Optional[torch.FloatTensor] = None
    
    batch_score_all: Optional[torch.FloatTensor] = None
    
    batch_score_1: Optional[torch.FloatTensor] = None
    
    batch_score_2: Optional[torch.FloatTensor] = None
    
    gdm_loss: Optional[torch.FloatTensor] = None
    
    gdm_loss_all: Optional[torch.FloatTensor] = None

def flatten_list(l):
    result = []
    if isinstance(l[0], list):
        for item in l:
            result += item
        return result
    else:
        return l


def split_sents(docs: List[str], tokenizer: BertTokenizer, max_len, args_max_num_sent, fix_num_sent=False):
    """
    sents_tokens: B*N_SENT L
    sents_mask: B N_SENT
    """
    doc_sents = []
    max_num_sents = 0
    padding_sent = "".join(["[SEP]" for _ in range(max_len)])
    for doc in docs:
        sents = sent_tokenize(doc)
        # sents = doc.split("[SEP]")
        doc_sents.append(sents)
        max_num_sents = max(max_num_sents, len(sents))
    
    if fix_num_sent:
        max_num_sents = args_max_num_sent
    else:
        max_num_sents = min(max_num_sents, args_max_num_sent)
        
    sents_mask = torch.ones(len(docs), max_num_sents)  # B N_SENT
    for i, sents in enumerate(doc_sents):
        sents = sents[:max_num_sents]
        if len(sents) < max_num_sents:
            sents_mask[i, -(max_num_sents - len(sents)):] = 0
            sents.extend([padding_sent for _ in range(max_num_sents - len(sents))])
        doc_sents[i] = sents 
    
    flatten_sents = flatten_list(doc_sents)
    sents_tokens = tokenizer(
        flatten_sents,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt"
    )  # B*N_SENT L 

    return sents_tokens, sents_mask
            

def get_extended_attention_mask(
    attention_mask,
    input_shape,
    device,
    is_decoder: bool,
    has_query: bool = False,
):
    """
    Makes broadcastable attention and causal masks so that future and masked tokens are ignored.

    Arguments:
        attention_mask (:obj:`torch.Tensor`):
            Mask with ones indicating tokens to attend to, zeros for tokens to ignore.
        input_shape (:obj:`Tuple[int]`):
            The shape of the input to the model.
        device: (:obj:`torch.device`):
            The device of the input to the model.

    Returns:
        :obj:`torch.Tensor` The extended attention mask, with a the same dtype as :obj:`attention_mask.dtype`.
    """
    # We can provide a self-attention mask of dimensions [batch_size, from_seq_length, to_seq_length]
    # ourselves in which case we just need to make it broadcastable to all heads.
    if attention_mask.dim() == 3:
        extended_attention_mask = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        # Provided a padding mask of dimensions [batch_size, seq_length]
        # - if the model is a decoder, apply a causal mask in addition to the padding mask
        # - if the model is an encoder, make the mask broadcastable to [batch_size, num_heads, seq_length, seq_length]
        if is_decoder:
            batch_size, seq_length = input_shape

            seq_ids = torch.arange(seq_length, device=device)
            causal_mask = (
                seq_ids[None, None, :].repeat(batch_size, seq_length, 1)
                <= seq_ids[None, :, None]
            )

            # add a prefix ones mask to the causal mask
            # causal and attention masks must have same type with pytorch version < 1.3
            causal_mask = causal_mask.to(attention_mask.dtype)

            if causal_mask.shape[1] < attention_mask.shape[1]:
                prefix_seq_len = attention_mask.shape[1] - causal_mask.shape[1]
                if has_query:  # UniLM style attention mask
                    causal_mask = torch.cat(
                        [
                            torch.zeros(
                                (batch_size, prefix_seq_len, seq_length),
                                device=device,
                                dtype=causal_mask.dtype,
                            ),
                            causal_mask,
                        ],
                        axis=1,
                    )
                causal_mask = torch.cat(
                    [
                        torch.ones(
                            (batch_size, causal_mask.shape[1], prefix_seq_len),
                            device=device,
                            dtype=causal_mask.dtype,
                        ),
                        causal_mask,
                    ],
                    axis=-1,
                )
            extended_attention_mask = (
                causal_mask[:, None, :, :] * attention_mask[:, None, None, :]
            )
        else:
            extended_attention_mask = attention_mask[:, None, None, :]
    else:
        raise ValueError(
            "Wrong shape for input_ids (shape {}) or attention_mask (shape {})".format(
                input_shape, attention_mask.shape
            )
        )

    # Since attention_mask is 1.0 for positions we want to attend and 0.0 for
    # masked positions, this operation will create a tensor which is 0.0 for
    # positions we want to attend and -10000.0 for masked positions.
    # Since we are adding it to the raw scores before the softmax, this is
    # effectively the same as removing these entirely.
    extended_attention_mask = extended_attention_mask.to(
        dtype=attention_mask.dtype
    )  # fp16 compatibility
    extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
    return extended_attention_mask

