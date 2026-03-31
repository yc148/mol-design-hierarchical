#!/bin/bash

# Set paths
DATA_PATH="../data/next_token_v3/mrtadf_frame"
SAVE_DIR="../weights/mrtadf_frame"
#WEIGHT_PATH="../weights/merged_weight_v0_3.pt"
WEIGHT_PATH="../checkpoints_generation_new_v3/checkpoint_last_no_proj.pt"
DICT_NAME="dict.txt"
CG_DICT_NAME="cg_dict.txt"

mkdir -p $SAVE_DIR

# Training parameters
BATCH_SIZE=16
UPDATE_FREQ=1
LR=1e-4
EPOCHS=30

# GPU and distributed configs
MASTER_PORT=10086
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    n_gpu=$(nvidia-smi -L | wc -l)
    export CUDA_VISIBLE_DEVICES=$(seq -s , 0 $(($n_gpu - 1)))
else
    IFS=',' read -r -a gpu_array <<< "$CUDA_VISIBLE_DEVICES"
    n_gpu=${#gpu_array[@]}
fi

export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1

echo "Training on $n_gpu GPUs with Data: $DATA_PATH"

# Run training
torchrun --nproc_per_node=$n_gpu --master_port=$MASTER_PORT \
    $(which unicore-train) $DATA_PATH \
    --user-dir . \
    --task hierarchical_generation \
    --loss hierarchical_generation_loss \
    --arch hierarchical_dual_encoder_late_fusion_base \
    --dict-name $DICT_NAME \
    --cg-dict-name $CG_DICT_NAME \
    --cg-encoder-attention-heads 64 \
    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
    --lr-scheduler polynomial_decay --lr $LR  --warmup-ratio 0.06 \
    --dropout 0.0 --attention-dropout 0.0 --weight-decay 0.0 \
    --batch-size $BATCH_SIZE --update-freq $UPDATE_FREQ \
    --finetune-from-model $WEIGHT_PATH \
    --save-dir $SAVE_DIR \
    --tensorboard-logdir $SAVE_DIR/tsb \
    --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
    --num-workers 8 \
    --spectral-dim 0 \
    --max-epoch $EPOCHS \
    --log-interval 50 --log-format simple \
    --validate-interval 1 --keep-last-epochs 1 --save-interval 1 \
    --best-checkpoint-metric valid_loss \
    --token-loss-weight 1.0 \
    --anchor-loss-weight 0.0 \
    --seed 42 \
    --ddp-backend=c10d \
    --find-unused-parameters \
    2>&1 | tee "${SAVE_DIR}/train.log"
