#!/bin/bash
#SBATCH --job-name=legacyflow
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out

set -eo pipefail

if [ -f "/shared/modules/init.sh" ]; then
  source /shared/modules/init.sh
fi

module purge
if [[ -s modules.txt ]]; then
  while IFS= read -r name || [[ -n $name ]]; do
    name=${name%$'\r'}
    [[ -z $name ]] || module load "$name"
  done < modules.txt
else
  module load python/3.12-sci
fi
module list
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

echo "=== Host & GPU Info ==="
hostname
lscpu | grep -E "Model name|CPU\(s\):" | head -n 3 || true
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv || true

echo "=== Running Public Evaluator ==="
python3 eval.py --solution solution.py --suite public --trials 5
