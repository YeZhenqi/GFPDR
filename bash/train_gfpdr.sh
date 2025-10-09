MODEL_NAME="GFPDR"

GPU_GROUPS="1,5"
FIRST_GPU=$(echo $GPU_GROUPS | cut -d',' -f1)
CKPT_SAVE_PATH="checkpoints/"

CUDA_VISIBLE_DEVICES=${GPU_GROUPS} torchrun --nproc_per_node=2 --master_port 29501 train/train_gfpdr.py \
    --model_name ${MODEL_NAME} \
    --corpus_path "corpus/wiki_corpus.json" \
    --dataset_path "dataset/train.json" \
    --trainset_path "dataset/train.json" \
    --devset_path "dataset/dev.json" \
    --testset_path "dataset/test.json" \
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
    --grad_accumulate_step 4 \
    --checkpoint_save_path ${CKPT_SAVE_PATH} \
    --checkpoint_file "" \
    --eval_interval 5000 \
    --ckpt_epoch_interval 4 \
    --heads 4 \
    --num_query_tokens 16 \
    --cross_attention_freq 2 \
    --embed_dim 256 \
    --max_node_num 40 \
    --max_txt_len 512 \
    --gnn_layers 2 \
    --use_amp true \
    --perturbation_rate 0.3 \
    --seed 123 \
    --use_gdm true \
    # --use_perturbation true \
    # --debug true \
    # --freeze_gnn true \
    # --use_wandb true \

CUDA_VISIBLE_DEVICES=${FIRST_GPU} python train/eval_gfpdr.py --path "${CKPT_SAVE_PATH}/${MODEL_NAME}"