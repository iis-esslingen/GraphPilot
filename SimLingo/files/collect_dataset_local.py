#!/usr/bin/env python3
"""
[GraphPilot] Generates a SimLingo + scene-graph dataset sequentially on a local machine
(without SLURM).
"""

from datetime import datetime
import glob
import os
from pathlib import Path
import random
import re
import subprocess
from tqdm import tqdm


def make_bash(
    code_dir,
    route_file_number,
    agent_name,
    route_file,
    ckeckpoint_endpoint,
    save_pth,
    seed,
    carla_root,
    town,
    repetition,
):
    save_slurm = save_pth.replace("data/", "slurm/")
    jobfile = f"{save_slurm}/run_files/start_files/{route_file_number}_Rep{repetition}.sh"
    Path(jobfile).parent.mkdir(parents=True, exist_ok=True)

    run_command = (
        "python leaderboard/leaderboard/leaderboard_evaluator_local.py "
        "--port=${FREE_WORLD_PORT} "
        "--traffic-manager-port=${TM_PORT} "
        "--traffic-manager-seed=${TM_SEED} "
        "--routes=${ROUTES} "
        "--repetitions=${REPETITIONS} "
        "--track=${CHALLENGE_TRACK_CODENAME} "
        "--checkpoint=${CHECKPOINT_ENDPOINT} "
        "--agent=${TEAM_AGENT} "
        "--agent-config=${TEAM_CONFIG} "
        "--debug=0 --resume=${RESUME} --timeout=600"
    )

    qsub_template = f"""#!/bin/bash
export SCENARIO_RUNNER_ROOT={code_dir}/scenario_runner_autopilot
export LEADERBOARD_ROOT={code_dir}/leaderboard_autopilot

# carla
export CARLA_ROOT={carla_root}
export CARLA_SERVER={carla_root}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:{carla_root}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:leaderboard_autopilot
export PYTHONPATH=$PYTHONPATH:scenario_runner_autopilot
export PYTHONPATH=$PYTHONPATH:{code_dir}
export REPETITIONS=1
export DEBUG_CHALLENGE=0
export TEAM_AGENT={agent_name}
export CHALLENGE_TRACK_CODENAME=MAP
export ROUTES={route_file}
export TOWN={town}
export REPETITION={repetition}
export TM_SEED={seed}

export CHECKPOINT_ENDPOINT={ckeckpoint_endpoint}
export TEAM_CONFIG={route_file}
export RESUME=1
export DATAGEN=1
export SAVE_PATH={save_pth}

echo "Start python"

export FREE_STREAMING_PORT=$1
export FREE_WORLD_PORT=$2
export TM_PORT=$3

echo "FREE_STREAMING_PORT: $FREE_STREAMING_PORT"
echo "FREE_WORLD_PORT: $FREE_WORLD_PORT"
echo "TM_PORT: $TM_PORT"

bash {carla_root}/CarlaUE4.sh \
     --world-port=$FREE_WORLD_PORT -RenderOffScreen -nosound -graphicsadapter=0 \
     -carla-streaming-port=$FREE_STREAMING_PORT &

sleep 20

{run_command}

pkill -9 -f CarlaUE4
"""
    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(qsub_template)
    return jobfile


def make_jobsub_file(
    save_path_data,
    jobname,
    route_file_number,
    partition_name,
    repetition,
    timeout="0-02:00",
):
    save_slurm = save_path_data.replace("data/", "slurm/")
    os.makedirs(f"{save_slurm}/run_files/logs", exist_ok=True)
    os.makedirs(f"{save_slurm}/run_files/job_files", exist_ok=True)
    os.makedirs(f"{save_slurm}/run_files/start_files", exist_ok=True)

    jobfile = f"{save_slurm}/run_files/job_files/{route_file_number}_Rep{repetition}.sh"
    qsub_template = f"""#!/bin/bash
echo "Job started: $(date)"

export FREE_STREAMING_PORT=$(shuf -i 10000-10400 -n 1)
export FREE_WORLD_PORT=$(shuf -i 20000-20400 -n 1)
export TM_PORT=$(shuf -i 30000-30400 -n 1)

sleep 2

echo "start python"
pwd
bash {save_slurm}/run_files/start_files/{route_file_number}_Rep{repetition}.sh \
      $FREE_STREAMING_PORT $FREE_WORLD_PORT $TM_PORT
"""
    with open(jobfile, "w", encoding="utf-8") as f:
        f.write(qsub_template)
    return jobfile


if __name__ == "__main__":
    repetitions = 1
    repetition_start = 0
    job_name = "collect"
    code_root = r"/path/to/simlingo"  # TODO: update path to your SimLingo repository
    carla_root = "/path/to/CARLA/root"  # TODO: update path to CARLA 0.9.15
    date = datetime.today().strftime("%Y_%m_%d")
    dataset_name = "simlingo_v2_" + date
    root_folder = r"database/"  # With trailing slash
    data_save_directory = root_folder + dataset_name

    route_folder = f"{code_root}/data/simlingo"
    routes = glob.glob(f"{route_folder}/**/*balanced*/*.xml", recursive=True)
    routes += glob.glob(f"{route_folder}/**/*lb1*/**/*.xml", recursive=True)

    random.seed(42)
    random.shuffle(routes)
    seed_counter = 1000000 * repetition_start - 1

    num_routes = len(routes)
    print("num_routes", num_routes)
    job_number = 1

    for repetition in range(repetition_start, repetitions):
        for route in tqdm(routes):
            seed_counter += 1
            try:
                town = re.search(r"Town(\d+)", route).group(0)
            except AttributeError:
                if "validation" in route:
                    town = "Town13"
                elif "training" in route:
                    town = "Town12"
                else:
                    print(f"Town not found in route {route}")
                    continue

            scenario_type = "/".join(route.split("/")[-5:-1])
            routefile_number = Path(route).stem
            ckpt_endpoint = (
                f"{code_root}/{data_save_directory}/results/"
                f"{scenario_type}/{routefile_number}_result.json"
            )
            if os.path.exists(ckpt_endpoint):
                job_number += 1
                continue

            save_path = f"{code_root}/{data_save_directory}/data/{scenario_type}"
            Path(save_path).mkdir(parents=True, exist_ok=True)
            agent = f"{code_root}/team_code/data_agent.py"

            make_bash(
                code_root,
                routefile_number,
                agent,
                route,
                ckpt_endpoint,
                save_path,
                seed_counter,
                carla_root,
                town,
                repetition,
            )
            job_file = make_jobsub_file(
                save_path,
                job_name,
                routefile_number,
                partition_name="local",
                repetition=repetition,
                timeout="0-04:00",
            )

            print(f"Running job locally: {job_name}_{routefile_number} ({job_number}/{num_routes})")
            subprocess.check_call(f"bash {job_file}", shell=True)
            print(f"Finished job {job_name}_{routefile_number}")
            job_number += 1

    print("ALL ROUTES COMPLETE.")
