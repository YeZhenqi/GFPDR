MODEL_NAME="GFPDR"

GPU_GROUPS="0"
FIRST_GPU=$(echo $GPU_GROUPS | cut -d',' -f1)
CKPT_SAVE_PATH="./checkpoints/"

CUDA_VISIBLE_DEVICES=${GPU_GROUPS} torchrun --nproc_per_node=1 --master_port 29501 train/train_gfpdr.py \
    --model_name ${MODEL_NAME} \
    --corpus_path "corpus/wiki_corpus.json" \
    --dataset_path "dataset/query_50neg.json" \
    --trainset_path "dataset/query_50neg.train.json" \
    --devset_path "dataset/query_50neg.dev.json" \
    --testset_path "dataset/query_50neg.test.json" \
    --graph_dir "graph_file/" \
    --retriever_backbone_path "roberta-base-adapt" \
    --train_negative_per_sample 2 \
    --eval_negative_per_sample 19 \
    --lr 1e-5 \
    --weight_decay 0.01 \
    --device "cuda" \
    --epochs 20 \
    --train_batch_size_per_gpu 1 \
    --eval_batch_size_per_gpu 2 \
    --grad_accumulate_step 8 \
    --checkpoint_save_path ${CKPT_SAVE_PATH} \
    --checkpoint_file "" \
    --eval_interval 5000 \
    --ckpt_epoch_interval 4 \
    --heads 4 \
    --num_query_tokens 32 \
    --cross_attention_freq 2 \
    --embed_dim 256 \
    --max_node_num 50 \
    --max_txt_len 512 \
    --gnn_layers 2 \
    --use_amp true \
    --use_perturbation true \
    --perturbation_rate 0.3 \
    --seed 42 \
    --use_gdm true \
    --use_wandb true \
    # --debug true \

CUDA_VISIBLE_DEVICES=${FIRST_GPU} python train/eval_gfpdr.py --path "${CKPT_SAVE_PATH}/${MODEL_NAME}"