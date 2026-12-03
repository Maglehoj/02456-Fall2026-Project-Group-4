#!/bin/bash
#BSUB -q gpuv100
#BSUB -J cyp_sweep
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=4GB]"
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 06:00
#BSUB -o outputs/sweep_%J.out
#BSUB -e outputs/sweep_%J.err
set -euo pipefail

# one hydra multirun sweep on the gpu, configurations run sequentially in this job
#   bsub -env "SWEEP=freeze, TASK=regression" < sweep.sh
# lsf splits -env on commas, so sweep lists are presets here instead of arguments
# freeze and enc_lr assume MODEL=molformer, molformer_frozen has neither key
SWEEP="${SWEEP:?Set SWEEP: freeze | enc_lr | head_lr}"
TASK="${TASK:-regression}"
MODEL="${MODEL:-molformer}"

case "$SWEEP" in
    freeze) OV='model.freeze_encoder=true,false seed=1,2,3' ;;
    enc_lr) OV='model.encoder_lr=1e-5,3e-5,1e-4 seed=1,2,3' ;;
    head_lr) OV='model.readout_lr=1e-3,1e-4 seed=1,2,3' ;;
    *) echo "Unknown SWEEP=$SWEEP" >&2; exit 2 ;;
esac
case "$TASK" in regression|classification) ;; *) echo "Invalid TASK=$TASK" >&2; exit 2;; esac

cd "${LS_SUBCWD:?Submit using bsub from the starter directory}"
source "${CYP_VENV:-$PWD/.venv}/bin/activate"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export DEVICE=cuda
[[ -f "conf/model/$MODEL.yaml" ]] || { echo "Unknown MODEL=$MODEL" >&2; exit 2; }
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA-enabled PyTorch/GPU required"'

../scripts/sweep.sh "${SWEEP}_${TASK}" "$TASK" "$MODEL" $OV
