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

modules=()
if [[ -e modules.txt ]]; then
  python_modules=()
  declare -A seen_modules=()
  line_no=0
  while IFS= read -r raw || [[ -n $raw ]]; do
    line_no=$((line_no + 1))
    name=${raw%$'\r'}
    if [[ -z "${name//[[:space:]]/}" ]]; then
      echo "ERROR: modules.txt line $line_no is blank. Remove empty lines and list one module per line." >&2
      exit 1
    fi
    if [[ "$name" != "${name#"${name%%[![:space:]]*}"}" || "$name" != "${name%"${name##*[![:space:]]}"}" ]]; then
      echo "ERROR: modules.txt line $line_no has extra spaces around '$name'. Remove leading/trailing whitespace." >&2
      exit 1
    fi
    case "$name" in
      python/3.12-sci|pytorch/2.6-cu124)
        python_modules+=("$name")
        ;;
      gcc/13|cuda/12.4)
        ;;
      *)
        echo "ERROR: Unsupported module '$name' in modules.txt (line $line_no). Allowed: python/3.12-sci or pytorch/2.6-cu124 (choose one), plus optional gcc/13 and/or cuda/12.4." >&2
        exit 1
        ;;
    esac
    if [[ -n "${seen_modules[$name]:-}" ]]; then
      echo "ERROR: Duplicate module '$name' in modules.txt (line $line_no). List each module only once." >&2
      exit 1
    fi
    seen_modules[$name]=1
    modules+=("$name")
  done < modules.txt
  if (( ${#python_modules[@]} == 0 )); then
    echo "ERROR: modules.txt is missing a Python stack. Add either python/3.12-sci or pytorch/2.6-cu124." >&2
    exit 1
  fi
  if (( ${#python_modules[@]} > 1 )); then
    echo "ERROR: modules.txt lists conflicting Python stacks (${python_modules[0]} and ${python_modules[1]}). Keep only one: remove python/3.12-sci if you use PyTorch, or remove pytorch/2.6-cu124." >&2
    exit 1
  fi
else
  modules=(python/3.12-sci)
fi

module purge
for name in "${modules[@]}"; do
  module load "$name"
done
module list
threads="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"

echo "=== Host, Slurm Allocation & GPU Info ==="
echo "Host: $(hostname) | CPU: $(lscpu | awk -F: '/Model name/{gsub(/^[ \t]+/, "", $2); print $2; exit}')"
echo "Slurm alloc: CPUs=${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-?}} | Mem=${SLURM_MEM_PER_NODE:-?} MiB | GPUs=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-?}} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
echo "Node cpuset: $(env -u OMP_NUM_THREADS nproc) logical CPUs ($(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)) | OMP/BLAS threads=${OMP_NUM_THREADS}"
numactl -s 2>/dev/null | awk '/^(policy|cpubind|membind):/{gsub(/[ \t]+$/, ""); printf "%s%s", (n++ ? " | " : "NUMA: "), $0} END{if (n) print ""}' || true
nvidia-smi --query-gpu=name,memory.total,power.limit --format=csv || true

echo "=== Running Public Evaluator ==="
python3 eval.py --solution solution.py --suite public --trials 5
