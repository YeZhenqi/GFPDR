GPU="0"
CKPT_PATH="checkpoints/your_checkpoint_path"

CUDA_VISIBLE_DEVICES=${GPU} python train/eval_gfpdr.py --path "${CKPT_PATH}"