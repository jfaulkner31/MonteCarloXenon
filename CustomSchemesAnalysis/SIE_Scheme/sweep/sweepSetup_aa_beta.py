import CustomSchemes
from pathlib import Path
import shutil


def copy_replace_lines(filename, lines_to_search, lines_to_write, the_filename):
  src = Path(filename)
  dst = Path(the_filename)

  if len(lines_to_search) != len(lines_to_write):
      raise ValueError("lines_to_search and lines_to_write must have the same length")

  replacements = {
      s.strip(): w
      for s, w in zip(lines_to_search, lines_to_write)
  }

  shutil.copy2(src, dst)

  lines = dst.read_text().splitlines()

  new_lines = [
      replacements.get(line.strip(), line)
      for line in lines
  ]

  dst.write_text("\n".join(new_lines) + "\n")


"""
Actually running stuff now.
"""

numIter = 100
orders = [1,2,3]
betas = [0.25,0.5,0.75,1.0,"variable"]
npg = 100000
sims = 20

for the_m in orders:
  for the_beta in betas:
    for the_sim_num in range(sims):
      the_npg = npg
      folder_name = f"aa{the_m}_b{the_beta}_s{the_sim_num+1}_npg{the_npg}"

      # If it exists, continue to the next part of the loop
      if Path(folder_name).exists():
        continue

      # Make the directory
      Path(folder_name).mkdir(parents=True, exist_ok=True)

      # The filename
      src = str(Path(CustomSchemes.__file__).parent / "aa_singlestep_SWEEP.py")
      slurm_src = str(Path(CustomSchemes.__file__).parent / "../CustomSchemesAnalysis/SIE_Scheme/sweep/aa_beta_job.slurm")

      # Destination
      dst = Path(folder_name) / "aa_singlestep_SWEEP.py"

      variable_beta = the_beta == "variable"
      beta = 1.0 if variable_beta else the_beta

      # Copy and replace lines : numIter, order, npg, beta
      lines_to_search = ["THE_NUMBER_OF_SOLVES = None", "THE_ANDERSON_ORDER = None", "THE_SCALE_NPG = None",
                         "THE_STARTING_NPG = None", "THE_BETA = 1.0", "THE_VARIABLE_BETA = False"]
      lines_to_write = [f"THE_NUMBER_OF_SOLVES = {numIter}", f"THE_ANDERSON_ORDER = {the_m}", "THE_SCALE_NPG = 1.0",
                        f"THE_STARTING_NPG = {the_npg}", f"THE_BETA = {beta}", f"THE_VARIABLE_BETA = {variable_beta}"]
      copy_replace_lines(filename=src, lines_to_search=lines_to_search, lines_to_write=lines_to_write, the_filename=dst)

      # Copy the slurm script now
      copy_replace_lines(filename=slurm_src, lines_to_search=["#SBATCH --job-name=JOB_NAME"],
                         lines_to_write=[f"#SBATCH --job-name={folder_name}"], the_filename=Path(folder_name) / "job.slurm")
