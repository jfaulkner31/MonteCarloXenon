"""Generate AA beta sweep inputs without running or submitting simulations."""

import argparse
from pathlib import Path


orders = [1, 2, 3]
betas = [0.25, 0.5, 0.75, 1.0, "variable"]
npg = 100000
sims = 20
num_iter = 100

SETUP_DIR = Path(__file__).resolve().parent
REPO_ROOT = SETUP_DIR.parents[2]
PYTHON_TEMPLATE = REPO_ROOT / "CustomSchemes" / "aa_singlestep_SWEEP.py"
SLURM_TEMPLATE = SETUP_DIR / "aa_beta_job.slurm"


def render_template(source: str, replacements: dict[str, str]) -> str:
  """Replace complete template lines, rejecting missing or duplicate settings."""
  lines = source.splitlines()
  for old in replacements:
    if lines.count(old) != 1:
      raise ValueError(f"Expected exactly one template line: {old!r}")
  return "\n".join(replacements.get(line, line) for line in lines) + "\n"


def generate_sweep(output_dir: Path = SETUP_DIR) -> tuple[int, int]:
  """Write the 300 case folders; matching inputs are safe to regenerate."""
  output_dir = Path(output_dir).resolve()
  python_source = PYTHON_TEMPLATE.read_text()
  slurm_source = SLURM_TEMPLATE.read_text()
  cases = []

  for the_m in orders:
    for the_beta in betas:
      for the_sim_num in range(sims):
        the_npg = npg
        folder_name = f"aa{the_m}_b{the_beta}_s{the_sim_num+1}_npg{the_npg}"
        variable_beta = the_beta == "variable"
        beta = 1.0 if variable_beta else float(the_beta)
        # Distinct, reproducible Monte Carlo seeds for all 300 simulations.
        seed = len(cases) + 1
        python_text = render_template(python_source, {
          "THE_NUMBER_OF_SOLVES = None": f"THE_NUMBER_OF_SOLVES = {num_iter}",
          "THE_ANDERSON_ORDER = None": f"THE_ANDERSON_ORDER = {the_m}",
          "THE_SCALE_NPG = None": "THE_SCALE_NPG = 1.0",
          "THE_STARTING_NPG = None": f"THE_STARTING_NPG = {the_npg}",
          "THE_BETA = 1.0": f"THE_BETA = {beta!r}",
          "THE_VARIABLE_BETA = False": f"THE_VARIABLE_BETA = {variable_beta!r}",
          "THE_RANDOM_SEED = None": f"THE_RANDOM_SEED = {seed}",
        })
        slurm_text = render_template(slurm_source, {
          "#SBATCH --job-name=JOB_NAME": f"#SBATCH --job-name={folder_name}",
        })
        cases.append((output_dir / folder_name, {
          PYTHON_TEMPLATE.name: python_text,
          "job.slurm": slurm_text,
        }))

  # Check every destination before writing, preserving existing inputs/results.
  for folder, files in cases:
    if folder.exists() and not folder.is_dir():
      raise FileExistsError(f"Case path is not a directory: {folder}")
    for name, content in files.items():
      target = folder / name
      if target.exists() and (not target.is_file() or target.read_text() != content):
        raise FileExistsError(f"Existing input differs; leaving it unchanged: {target}")

  created = 0
  for folder, files in cases:
    if not folder.exists():
      created += 1
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
      target = folder / name
      if not target.exists():
        target.write_text(content)
  return created, len(cases) - created


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output-dir", type=Path, default=SETUP_DIR,
                      help="Parent directory for case folders (default: beside this script).")
  args = parser.parse_args()
  created, existing = generate_sweep(args.output_dir)
  print(f"Prepared {created + existing} cases in {args.output_dir.resolve()} "
        f"({created} new folders, {existing} existing folders).")
  print("Generated inputs only; no simulations were run or submitted.")
