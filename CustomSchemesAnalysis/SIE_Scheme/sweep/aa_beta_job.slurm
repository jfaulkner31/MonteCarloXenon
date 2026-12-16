#!/bin/bash
#SBATCH --job-name=JOB_NAME
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=384
#SBATCH --mem=0
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --wckey=neup
#SBATCH --mail-user=jfaulkner31@gatech.edu
#SBATCH --mail-type=BEGIN,END,FAIL

# Cluster settings follow the existing job.slurm in this directory.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate schemes
export PYTHONPATH="/home/fauljona/MonteCarloXenon:${PYTHONPATH:-}"
module load openmc
export OPENMC_CROSS_SECTIONS=/home/fauljona/ondemand/data/endfb-vii.1-hdf5/cross_sections.xml

# Submit from the individual case folder when ready to run.
cd "${SLURM_SUBMIT_DIR:?}"
python aa_singlestep_SWEEP.py >> LOGGING.LOG 2>&1
