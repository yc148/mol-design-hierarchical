#!/bin/bash

# Set paths
DATA_PATH="../data/cg_v2"
SAVE_DIR="../cg_weights/checkpoints_cg_pretrain_v4"
mkdir -p $SAVE_DIR

# Training parameters
BATCH_SIZE=256
UPDATE_FREQ=1
LR=1e-4
EPOCHS=220

# GPU and distributed configs
MASTER_PORT=10067
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    n_gpu=$(nvidia-smi -L | wc -l)
    export CUDA_VISIBLE_DEVICES=$(seq -s , 0 $(($n_gpu - 1)))
else
    IFS=',' read -r -a gpu_array <<< "$CUDA_VISIBLE_DEVICES"
    n_gpu=${#gpu_array[@]}
fi

export NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1

# Run training
torchrun --nproc_per_node=$n_gpu --master_port=$MASTER_PORT \
    $(which unicore-train) $DATA_PATH \
    --user-dir . \
    --train-subset train --valid-subset valid \
    --task cg_pretraining \
    --arch cg_unimol_base \
    --loss cg_unimol \
    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
    --lr-scheduler polynomial_decay --lr $LR --warmup-ratio 0.06  \
    --max-epoch $EPOCHS \
    --batch-size $BATCH_SIZE --update-freq $UPDATE_FREQ \
    --save-dir $SAVE_DIR \
    --tensorboard-logdir $SAVE_DIR/logs \
    --ddp-backend=c10d \
    --num-workers 8 \
    --fp16 \
    --dict-name cg_dict.txt \
    --masked-token-loss 1.0 \
    --masked-coord-loss 1.0 \
    --masked-dist-loss 100.0 \
    --x-norm-loss 0.01 \
    --delta-pair-repr-norm-loss 0.01 \
    --validate-interval 1 --keep-last-epochs 1 --save-interval 1 \
    --log-interval 5000 \
    --log-format simple \
    --seed 42 \
    --fp16-init-scale 4 --fp16-scale-window 256 \
    --patience 2000 \
    --find-unused-parameters \
    --all-gather-list-size 666666 \
    --best-checkpoint-metric valid_loss \
    2>&1 | tee "${SAVE_DIR}/train.log" 