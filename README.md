# Graph-Fusion Procedural Document Retriever
Code repository for the paper: Sequence Structure Aware Retriever for Procedural Document Retrieval: A New Dataset and Baseline (EMNLP 2025, Findings) 

## Dataset
Procedural Questions Download: [Procedural_Questions](https://huggingface.co/datasets/yzq777/Procedural_Questions) 
The dataset contains following files / folder:
- `corpus_wiki.json`
- `query_50neg.train.json`
- `query_50neg.dev.json`
- `query_50neg.test.json`
- `corpus_cache.json`
- `procedural_graph/`

### corpus_wiki.json
`corpus_wiki.json` is the corpus of Procedural Questions which most collected by [Wu et al.](https://arxiv.org/abs/2110.08486) Each data entry in the json file containing the following fields:
- `url`: The url of  the procedural task.
- `title`: The title of  the procedural task.
- `summary`: The summary of the procedural task.
- `section`: A list of different methods to complete the procedural task. Each data entry in the list containing the following fields:
	- `method`: The name of the method to complete the task.
	- `steps`: A steps list that this method should do. Each data entry in the list is a string.
In our experiment settings, each method is seen as a procedural document which we use key format `{title}-{method}` to identify.

### query_50neg.xxx.json
`query_50neg.xxx.json` is the query set of Procedural Questions. `train`, `dev` and `test` refers to different data splits. Each data entry in the json file containing the following fields:
- `qid`: The id of query.
- `title`: The title of the ground truth document.
- `method`: The method of the ground truth document.
- `question`: The execution failures the user encounter when executing the procedural task.
- `operations`: The operations the user do.
- `answer`: The solution to resolve the failure.
- `negative`: The list of hard negative document mining by BM25. Each data entry in the list containing the following fields:
	- `title`: The title of the negative document.
	- `method`: The method of negative document.

### corpus_cache.json
`corpus_cache.json` is the corpus file after preprocessing that reduce the length of document to meet the token length limitations of retrievers. It is a dictionary and each data entry means:
- `{title}-{method}`: `{corresponding steps content}`

### procedural_graphs/
`procedural_graphs/` is the folder that store procedural graphs of the procedural document. It contains a json file `key2safe_key.json` and text file of procedural graphs. `key2safe_key.json` is the mapping of procedural document identifier (i.e. `{title}-{method}`) to its corresponding graph filename. Graph text files are stored in the format of Diagraph of [Graphviz](https://graphviz.org/) library.  

## Model Checkpoints
1. To trian GFPDR, download Roberta-base checkpoints first from [Roberta-base-adapt](https://huggingface.co/yzq777/Roberta-base-adapt).
1. GFPDR checkpoints download from [GFPDR](https://huggingface.co/yzq777/GFPDR).
2. Checkpoints for other experiments can be found in [Google Drive]().

## Environment Setup
Build up the conda environment (python==3.10, torch==2.2.2):
```
conda env create gfpdr python=3.10
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cuxxx (xxx is your cuda version)
pip install -r requirement.txt
```

## Evaluation
Run scripts:
```
bash bash/eval_gfpdr.sh
```

### Training
Run scripts:
```
bash bash/train_gfpdr.sh
```