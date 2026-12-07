#!/bin/bash
#SBATCH --job-name=cosi-nf-hist
#SBATCH --partition=gpu_a100
#SBATCH --constraint=rome
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --output=cosi-nf-hist-%j.log

# On NASA NCCS Discover, activate the CUDA-enabled Python environment with
# this branch of cosipy[ML] installed, then submit from writable scratch:
# sbatch -A YOUR_ALLOCATION discover_nf_hist.sbatch MODEL.pt TEMPLATE.h5 OUTPUT.h5
# The unzipped template supplies NuLambda, Phi, Theta and Zeta (including
# its polarization convention). Use hist_nn for the nside=8 relative grid.
# https://www.nccs.nasa.gov/discover-gpu/
set -euo pipefail
if [[ $# != 3 || ! -r $1 || ! -r $2 || -e $3 ]]; then
    echo "Usage: sbatch $0 MODEL.pt TEMPLATE.h5 NEW_OUTPUT.h5" >&2
    exit 2
fi
export OMP_NUM_THREADS=1
# Publish the result after both IRF and AEFF are complete.
workdir=$(mktemp -d -- "$(dirname -- "$3")/.nf-hist-XXXXXX")
trap 'rm -rf -- "$workdir"' EXIT
# Some sphericart releases open libcudart.so and libnvrtc.so by name,
# whereas NVIDIA's CUDA 12 Python wheels ship only versioned libraries.
# Make job-local aliases for the active PyTorch runtime.
site_lib=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
cuda_major=$(python -c 'import torch; print((torch.version.cuda or "cpu").split(".")[0])')
for library in "$site_lib/nvidia/cuda_runtime/lib/libcudart.so.$cuda_major" \
               "$site_lib/nvidia/cuda_nvrtc/lib/libnvrtc.so.$cuda_major"; do
    if [[ -f $library ]]; then
        name=${library##*/}
        ln -s -- "$library" "$workdir/${name%.*}"
        export LD_LIBRARY_PATH="${library%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
export LD_LIBRARY_PATH="$workdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Exercise the effective-area dependency before starting the worker pool.
srun --ntasks=1 python - <<'PYGPU'
import torch
from sphericart.torch import SphericalHarmonics

xyz = torch.ones((1, 3), device="cuda")
SphericalHarmonics(1)(xyz)
torch.cuda.synchronize()
print("sphericart GPU check passed on", torch.cuda.get_device_name())
PYGPU

srun --ntasks=1 python -m cosipy.response.scripts.IRFRelativeHist.relative_hist_irf_from_nf_response \
    --device cuda --model "$1" --template "$2" --output "$workdir/response.h5" \
    --calibrate --calibration-samples "${CALIBRATION_SAMPLES:-8192}" \
    --ei-edges 100 125 160 250 360 500 725 1100 1500 1950 2350 2700 3100 3500 4000 4600 5400 6400 7700 9100 10000 \
    --epsilon-edges -1 -0.975 -0.94 -0.895 -0.82 -0.72 -0.59 -0.39 -0.26 -0.16 -0.08 -0.039 -0.018 -0.0095 -0.0055 -0.003 -0.0015 -0.0005 0.0005 0.0015 0.003 0.0055 0.01 0.017 0.025 0.039 0.2
ln -- "$workdir/response.h5" "$3"
