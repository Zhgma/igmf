export PYTHONPATH="/data/home/sczd377/.conda/envs/gmzhang_mf:$PYTHONPATH"

CFG_FILE='./cfgs/mambafusion_models/mamba_fusion_mamhead.yaml'
EXTRA_TAG='mamba_fusion_mamhead_modulation_zeroinit_radius20'

# CFG_FILE='./cfgs/mambafusion_models/mamba_fusion.yaml'
# EXTRA_TAG='mamba_fusion'

GPUS=2
BATCH_SIZE=4
EXTRA_TAG="${EXTRA_TAG}_bs${BATCH_SIZE}"
EXTRA_TAG="${EXTRA_TAG}_debug"

PORT=29988

export OMP_NUM_THREADS=24
python -m torch.distributed.launch --nproc_per_node=$GPUS --rdzv_endpoint=localhost:${PORT} train.py --launcher pytorch \
--cfg_file $CFG_FILE --extra_tag $EXTRA_TAG --batch_size $BATCH_SIZE --sync_bn \
--pretrained_model ../ckpts/pretrained.pth --logger_iter_interval 1000