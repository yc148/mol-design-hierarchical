#!/bin/bash

# Avoid MKL threading layer conflicts with libgomp
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=1


# 2. Run Training
MASTER_PORT=${MASTER_PORT:-10068}
RUN_TAG=${RUN_TAG:-$(date +"%Y%m%d_%H%M%S")_p${MASTER_PORT}}
DATA_PATH="../gfn_data/mrtadf_frame/hwhm"
SAVE_DIR="../gfn_checkpoints/mrtadf_frame/hwhm"
WEIGHT_PATH="../weights/mrtadf_frame/checkpoint_best.pt"
OUTPUT_TOKEN_PATH="../gflownet_raw_data/mrtadf_frame/ar_data/tokens_standardized.pkl"
ATOM_DICT_NAME="dict.txt"
CG_DICT_NAME="cg_dict.txt"
PROPERTY_DICT_PATH="$DATA_PATH/$ATOM_DICT_NAME"
LOG_DIR="$SAVE_DIR/logs"
mkdir -p $SAVE_DIR $LOG_DIR
export UNIMOL_FS_SYNC_RUN_TAG="$RUN_TAG"
export UNIMOL_FS_SYNC_BASE_DIR="$SAVE_DIR/fs_sync"

# Property model (forward spectrum predictor)
PROPERTY_MODEL_PATH="../gflownet_raw_data/spectrum_rdkit/mrtadf_frame/0224_grid_absopv_spec_longtrain_epoch_500_lr_0.0001_bsz_32_dropout_0_warmup_0.06_gpu_1_layers_15/modified.pt"

# Bootstrap config
BOOTSTRAP_SAMPLING=1
ALLOW_MISSING_TRAIN_LMDB=1

# Online sampling warmup
# 0: no reference samples / allow bootstrap before epoch 1
# >1: train on existing train.lmdb for warmup epochs, then start online sampling
SAMPLING_START_EPOCH=6
SAMPLING_INTERVAL_EPOCHS=4

# Reward config
# Switch here only:
#   REWARD_FAMILY="absorption" # -> use absorption reward
#   REWARD_FAMILY="emission"  # -> use emission reward
REWARD_FAMILY="fwhm"       # -> use first-peak FWHM reward

# First-peak FWHM reward options
FWHM_REWARD_MODE="first_peak_fwhm"
# HWHM target in nm (first_peak_fwhm mode compares HWHM, despite legacy arg name)
FWHM_TARGET="6.0"
FWHM_REWARD_TEMP="0.6"

# Explicit stopping action config
ENABLE_STOP_ACTION=1
MIN_STOP_STEPS=5
STOP_GREEDY=0
STOP_INIT_PROB=0.1
STOP_BCE_WEIGHT=0.05
STOP_BCE_POS_WEIGHT=3.0
STOP_BCE_START_EPOCH=2
STOP_BCE_WARMUP_EPOCHS=3
STOP_BCE_DECAY_START_EPOCH=0
STOP_BCE_DECAY_EPOCHS=0
STOP_REWARD_WEIGHT_POWER=1.0
STOP_VALUE_WEIGHT=0.5
STOP_VALUE_CLAMP_MIN=-20.0
STOP_VALUE_CLAMP_MAX=0.0
STOP_VALUE_START_EPOCH=4
STOP_VALUE_WARMUP_EPOCHS=3

# Emission reward options
EMISSION_REWARD_MODE="red_emission"   # red_emission / green_emission / blue_emission
EMISSION_REWARD_TEMP="0.1"

# Absorption reward options
ABSORPTION_REWARD_MODE="absorption_weighted"  # absorption_intensity / absorption_peak / absorption_weighted
ABSORPTION_REWARD_TEMP="20000"
ABSORPTION_TARGET_INTENSITY="220000"
ABSORPTION_PEAK_TARGET="3.0"
ABSORPTION_CENTROID_WINDOW="0.5"
ABSORPTION_PEAK_KERNEL="gaussian"
ABSORPTION_PEAK_SIGMA="0.2"
ABSORPTION_REWARD_WEIGHTS="0.8,0.2"

case "$REWARD_FAMILY" in
    absorption)
        REWARD_MODE="$ABSORPTION_REWARD_MODE"
        REWARD_TEMP="$ABSORPTION_REWARD_TEMP"
        PROPERTY_SPECTRUM_MIN="1.5"
        PROPERTY_SPECTRUM_MAX="10.0"
        REWARD_SPECTRUM_MIN="1.5"
        REWARD_SPECTRUM_MAX="10.0"
        PROPERTY_SPECTRUM_POINTS="181"
        ;;
    emission)
        REWARD_MODE="$EMISSION_REWARD_MODE"
        REWARD_TEMP="$EMISSION_REWARD_TEMP"
        PROPERTY_SPECTRUM_MIN="1.5498"
        PROPERTY_SPECTRUM_MAX="3.5428"
        REWARD_SPECTRUM_MIN="1.5498"
        REWARD_SPECTRUM_MAX="3.5428"
        PROPERTY_SPECTRUM_POINTS="450"
        ;;
    fwhm)
        REWARD_MODE="$FWHM_REWARD_MODE"
        REWARD_TEMP="$FWHM_REWARD_TEMP"
        PROPERTY_SPECTRUM_MIN="1.5498"
        PROPERTY_SPECTRUM_MAX="3.5428"
        REWARD_SPECTRUM_MIN="1.5498"
        REWARD_SPECTRUM_MAX="3.5428"
        PROPERTY_SPECTRUM_POINTS="450"
        ;;
    *)
        echo "Unsupported REWARD_FAMILY: $REWARD_FAMILY"
        exit 1
        ;;
esac

REWARD_ARGS=(
    --reward-mode "$REWARD_MODE"
    --reward-temp "$REWARD_TEMP"
)

case "$REWARD_MODE" in
    absorption_weighted|absorption_intensity|absorption_peak)
        REWARD_ARGS+=(
            --reward-target-intensity "$ABSORPTION_TARGET_INTENSITY"
            --reward-peak-target "$ABSORPTION_PEAK_TARGET"
            --reward-centroid-window "$ABSORPTION_CENTROID_WINDOW"
            --reward-peak-kernel "$ABSORPTION_PEAK_KERNEL"
            --reward-peak-sigma "$ABSORPTION_PEAK_SIGMA"
            --reward-weights "$ABSORPTION_REWARD_WEIGHTS"
        )
        ;;
    red_emission|green_emission|blue_emission)
        ;;
    first_peak_fwhm)
        REWARD_ARGS+=(
            --reward-fwhm-target "$FWHM_TARGET"
        )
        ;;
    *)
        echo "Unsupported REWARD_MODE: $REWARD_MODE"
        exit 1
        ;;
esac

echo "Starting Training..."
# GPU and distributed configs
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    n_gpu=$(nvidia-smi -L | wc -l)
    export CUDA_VISIBLE_DEVICES=$(seq -s , 0 $(($n_gpu - 1)))
else
    IFS=',' read -r -a gpu_array <<< "$CUDA_VISIBLE_DEVICES"
    n_gpu=${#gpu_array[@]}
fi

timestamp="$RUN_TAG"
log_file="$LOG_DIR/train_${timestamp}.log"

PYTHON_BIN="$CONDA_PREFIX/bin/python"
TORCHRUN_BIN="$CONDA_PREFIX/bin/torchrun"
UNICORE_TRAIN_BIN="$CONDA_PREFIX/bin/unicore-train"

# Note: Using small batch size because each sample is a trajectory
$TORCHRUN_BIN --nproc_per_node=$n_gpu --master_port=$MASTER_PORT \
    $UNICORE_TRAIN_BIN $DATA_PATH \
    --user-dir . \
    --task gflownet_generation_stop \
    --loss subtb_loss_stop \
    --arch gflownet_model_v2_stop_base \
    --dict-name "$ATOM_DICT_NAME" \
    --cg-dict-name "$CG_DICT_NAME" \
    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
    --lr 1e-4 \
    --dropout 0.0 --attention-dropout 0.0 --weight-decay 0.0 \
    --finetune-from-model $WEIGHT_PATH \
    --batch-size 16 \
    --dynamic-pool-size 3 \
    --gen-num-workers 16 \
    --update-freq 1 \
    --subtb-lambda 1.0 \
    --subtb-max-len 5 \
    --max-epoch 100 \
    --save-dir $SAVE_DIR \
    --cg-encoder-attention-heads 64 \
    --num-workers 8 \
    --spectral-dim 0 \
    --token-path "$OUTPUT_TOKEN_PATH" \
    --log-interval 30 --log-format simple \
    --samples-per-epoch 1024 \
    --max-steps 15 \
    --gen-batch-size 16 \
    --min-steps-save "$MIN_STOP_STEPS" \
    --property-model-path "$PROPERTY_MODEL_PATH" \
    --property-dict-path "$PROPERTY_DICT_PATH" \
    --property-spectrum-min "$PROPERTY_SPECTRUM_MIN" \
    --property-spectrum-max "$PROPERTY_SPECTRUM_MAX" \
    --property-spectrum-points "$PROPERTY_SPECTRUM_POINTS" \
    "${REWARD_ARGS[@]}" \
    --reward-spectrum-min "$REWARD_SPECTRUM_MIN" \
    --reward-spectrum-max "$REWARD_SPECTRUM_MAX" \
    --property-batch-size 64 \
    --seed 42 \
    --ddp-backend=c10d \
    --enable-active-learning \
    $( [ "$ENABLE_STOP_ACTION" = "1" ] && echo "--enable-stop-action" ) \
    --min-stop-steps "$MIN_STOP_STEPS" \
    --stop-init-prob "$STOP_INIT_PROB" \
    --stop-bce-weight "$STOP_BCE_WEIGHT" \
    --stop-bce-pos-weight "$STOP_BCE_POS_WEIGHT" \
    --stop-bce-start-epoch "$STOP_BCE_START_EPOCH" \
    --stop-bce-warmup-epochs "$STOP_BCE_WARMUP_EPOCHS" \
    --stop-bce-decay-start-epoch "$STOP_BCE_DECAY_START_EPOCH" \
    --stop-bce-decay-epochs "$STOP_BCE_DECAY_EPOCHS" \
    --stop-reward-weight-power "$STOP_REWARD_WEIGHT_POWER" \
    --stop-value-weight "$STOP_VALUE_WEIGHT" \
    --stop-value-clamp-min "$STOP_VALUE_CLAMP_MIN" \
    --stop-value-clamp-max "$STOP_VALUE_CLAMP_MAX" \
    --stop-value-start-epoch "$STOP_VALUE_START_EPOCH" \
    --stop-value-warmup-epochs "$STOP_VALUE_WARMUP_EPOCHS" \
    $( [ "$STOP_GREEDY" = "1" ] && echo "--stop-greedy" ) \
    $( [ "$BOOTSTRAP_SAMPLING" = "1" ] && echo "--bootstrap-sampling" ) \
    $( [ "$ALLOW_MISSING_TRAIN_LMDB" = "1" ] && echo "--allow-missing-train-lmdb" ) \
    --sampling-start-epoch "$SAMPLING_START_EPOCH" \
    --sampling-interval-epochs "$SAMPLING_INTERVAL_EPOCHS" \
    --best-checkpoint-metric valid_loss \
    --validate-interval 1 --keep-last-epochs 1 --save-interval 1 \
    --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
    --find-unused-parameters \
    2>&1 | tee "$log_file"

