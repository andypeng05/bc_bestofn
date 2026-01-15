import os
from functools import partial


def get_sort_value(command, sort_by):
    # Find the value for the sort_by key in the command
    parts = command.split()
    for part in parts:
        if part.startswith(f"--{sort_by}="):
            value = part.split("=", 1)[1]  # Get value after the first "="
            # Try to convert to int for natural sorting
            try:
                return int(value)
            except ValueError:
                # If not an integer, return as string
                return value
    return ""  # Default empty string if key not found


class SbatchGenerator:
    def __init__(
        self,
        prefix=("MUJOCO_GL=egl", "python main.py"),
        j=1,
        limit=None,
        ram_gb=55,
        qos="rail_gpu4_high",  # "rail_gpu4_normal" (8), "rail_gpu4_high" (16), "rail_gpu4_low" (8), "rail_gpu4_lowest" (unlimited)
        job_name="distill_bc",
        user="andypeng",
        auto_fill_qos=False,
        use_conda=False,
        exclude_nodes=False,
    ):
        self.prefix = list(prefix)
        self.commands = []
        self.j = j
        self.limit = limit
        self.ram_gb = ram_gb
        self.job_name = job_name
        self.user = user
        self.qos = qos
        self.auto_fill_qos = auto_fill_qos

        # QOS tiers and capacities (concurrent array tasks per tier)
        # Note: capacities represent safe concurrency caps
        self.qos_tiers = [
            ("rail_gpu4_high", 16),
            ("rail_gpu4_normal", 8),
            ("rail_gpu4_low", 8),
            ("rail_gpu4_lowest", None),  # unlimited
        ]

        if self.auto_fill_qos:
            assert self.limit is None, "Don't specify the limit, it will be auto filled"
        self.use_conda = use_conda
        self.exclude_nodes = exclude_nodes

    def add_common_prefix(self, args):
        for key, value in args.items():
            self.prefix.append(f"--{key}={value}")

    def add_run(self, args):
        command_comps = []
        command_comps.extend(self.prefix)
        for key, value in args.items():
            command_comps.append(f"--{key}={value}")
        self.commands.append(" ".join(command_comps))

    def generate_str(self, sort_by=None):
        # Sort commands by the specified key if sort_by is provided
        if sort_by is not None:
            self.commands.sort(key=partial(get_sort_value, sort_by=sort_by))

        num_jobs = len(self.commands)

        num_arr = (num_jobs - 1) // self.j + 1
        print("\n".join(self.commands))

        path = "~" + os.getcwd()[len(os.path.expanduser("~")) :]

        d_str = "\n  ".join(
            [
                "[{}]='{}'".format(i + 1, command)
                for i, command in enumerate(self.commands)
            ]
        )

        # Base sbatch worker script (can be used directly with sbatch).
        # Supports JOB_OFFSET env var to slice the commands when used by a submitter.
        sbatch_str = f"""#!/bin/bash
#SBATCH --job-name={self.job_name}
#SBATCH --open-mode=append
#SBATCH -o /global/scratch/users/{self.user}/logs/%A_%a.out
#SBATCH -e /global/scratch/users/{self.user}/logs/%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem={self.ram_gb}G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A5000:1
#SBATCH --account=co_rail
#SBATCH --partition=savio4_gpu
#SBATCH --requeue
#SBATCH --qos={self.qos}
#SBATCH --requeue
#SBATCH --array=1-{num_arr}%{self.limit}
{"#SBATCH -x n0130.savio4,n0139.savio4" if self.exclude_nodes else ""}

TASK_ID=$((SLURM_ARRAY_TASK_ID-1))
PARALLEL_N={self.j}
JOB_N={num_jobs}

# Allow slicing the command list when submitted via a submitter script
JOB_OFFSET=${{JOB_OFFSET:-0}}
COM_ID_S=$((JOB_OFFSET + TASK_ID * PARALLEL_N + 1))
# module load gnu-parallel
source ~/.bashrc

declare -a commands=(
  {d_str}
)

cd {path}
{"conda activate bfn" if self.use_conda else "source .venv/bin/activate"}

parallel --delay 20 --linebuffer -j {self.j} {{1}} ::: \"${{commands[@]:$COM_ID_S:$PARALLEL_N}}\"
        """
        if not self.auto_fill_qos:
            # submit jobs under a single specified QOS tier
            print(f"Created {num_arr} jobs under QOS {self.qos}")
            return sbatch_str

        # If auto_fill_qos is enabled, generate a submitter script that splits work
        # across QOS tiers according to their capacities and total concurrency limit.
        # The submitter writes the worker script to a temp file and submits slices
        # with appropriate QOS, array size, and JOB_OFFSET.

        # Compute number of array entries (each runs j commands)
        total_arrays = num_arr

        # Determine effective per-tier caps, honoring overall limit
        finite_caps = [(q, c) for q, c in self.qos_tiers if c is not None]
        total_cap = sum(c for _, c in finite_caps)

        # Compute how many array indices to allocate per finite tier
        alloc = []  # list of (qos, cap, n_arrays)
        remaining_arrays = total_arrays
        remaining_cap = total_cap
        for i, (qos, cap) in enumerate(finite_caps):
            if remaining_arrays <= 0:
                alloc.append((qos, cap, 0))
                continue
            if remaining_cap <= 0:
                alloc.append((qos, cap, 0))
                continue
            share = min(cap, remaining_arrays)
            alloc.append((qos, cap, share))
            remaining_arrays -= share
            remaining_cap -= cap

        # Whatever remains goes to lowest (unlimited) tier
        lowest_qos, _ = self.qos_tiers[-1]
        alloc.append((lowest_qos, None, max(0, remaining_arrays)))

        # Build submitter script that writes a worker file and submits slices
        submitter = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            "",
            f"# Auto-submit across QOS tiers for job: {self.job_name}",
            "# Usage: bash this_script.sh",
            "",
            "# Create a temporary worker file",
            "worker_file=$(mktemp)",
            "cat > \"$worker_file\" <<'SBATCH_WORKER'",
            sbatch_str,
            "SBATCH_WORKER",
            'chmod +x "$worker_file"',
            "",
            "echo 'Submitting array slices across QOS tiers...'",
            "job_offset=0",
        ]

        for qos, cap, n_arrays in alloc:
            if n_arrays <= 0:
                continue
            tier_cap = cap if cap is not None else n_arrays
            submitter.extend(
                [
                    f"echo '  QOS {qos}: arrays 1-{n_arrays}%{tier_cap} (offset ${{job_offset}})'",
                    f'sbatch --qos={qos} --array=1-{n_arrays}%{tier_cap} --export=ALL,JOB_OFFSET=${{job_offset}} "$worker_file"',
                    f"job_offset=$((job_offset + {n_arrays}))",
                ]
            )

        submitter.extend(
            [
                "echo 'Done. Worker script kept at: ' \"$worker_file\"",
            ]
        )

        return "\n".join(submitter)
        return sbatch_str

    def generate_local_str(self, sort_by=None):
        if sort_by is not None:
            self.commands.sort(key=partial(get_sort_value, sort_by=sort_by))

        d_str = "\n".join(self.commands)

        sbatch_str = (
            """#!/usr/bin/env bash
set -uo pipefail
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl

# ---- Make one snapshot of the CURRENT code and run everything from it ----
REPO_ROOT="$(pwd)"
TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

# Copy working tree minus junk/cache
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.mypy_cache' \
  --exclude '.pytest_cache' \
  --exclude '.DS_Store' \
  --exclude '*.pyc' \
  --exclude 'exp/' \
  "$REPO_ROOT"/ "$TMP"/

cd "$TMP"

"""
            + d_str
        )
        return sbatch_str
