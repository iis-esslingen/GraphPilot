#!/bin/bash
# [GraphPilot] Headless CARLA evaluation script supporting env-var overrides

BENCHMARK="${1:-benchmark_long}"
export BENCHMARK

export CARLA_ROOT="${CARLA_ROOT:-carla}"
export SDL_AUDIODRIVER=dummy
export ALSA_CARD=none

export PT=$(($RANDOM % 1000 + 16000))
bash "${CARLA_ROOT}/CarlaUE4.sh" --world-port=$PT -RenderOffScreen &
CARLA_PID=$!
trap "kill $CARLA_PID 2>/dev/null || true" EXIT

# Wait for CARLA server to accept connections
echo "Waiting for CARLA to be ready on port $PT..."
RETRIES=100
until nc -z localhost $PT || [ $RETRIES -eq 0 ]; do
  echo "Still waiting for CARLA... ($RETRIES retries left)"
  sleep 10
  ((RETRIES--))
done

if [ "$RETRIES" -eq 0 ]; then
    echo "Error: CARLA simulator failed to start within expected time."
    exit 1
fi

echo "CARLA ready, launching leaderboard_evaluator.py"

export CARLA_SERVER=${CARLA_ROOT}/CarlaUE4.sh
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI
export PYTHONPATH=$PYTHONPATH:${CARLA_ROOT}/PythonAPI/carla
export PYTHONPATH=$PYTHONPATH:$CARLA_ROOT/PythonAPI/carla/dist/carla-0.9.10-py3.7-linux-x86_64.egg
export PYTHONPATH=$PYTHONPATH:leaderboard
export PYTHONPATH=$PYTHONPATH:leaderboard/team_code
export PYTHONPATH=$PYTHONPATH:scenario_runner
export PYTHONPATH=$PYTHONPATH:LAVIS
export PYTHONPATH=$PYTHONPATH:$(pwd)

export LEADERBOARD_ROOT=leaderboard
export CHALLENGE_TRACK_CODENAME=SENSORS
export PORT=$PT
export TM_PORT=$(($PT+500))
export DEBUG_CHALLENGE=${DEBUG_CHALLENGE:-0}
export REPETITIONS=${REPETITIONS:-3}
export ROUTES=${ROUTES:-langauto/${BENCHMARK}.xml}
export TEAM_AGENT=${TEAM_AGENT:-leaderboard/team_code/bevdriver_agent.py}
export TEAM_CONFIG=${TEAM_CONFIG:-leaderboard/team_code/bevdriver_config.py}
export CHECKPOINT_ENDPOINT=${CHECKPOINT_ENDPOINT:-results/${BENCHMARK}_results.json}
export SCENARIOS=${SCENARIOS:-leaderboard/data/official/all_towns_traffic_scenarios_public.json}
export RESUME=${RESUME:-True}

mkdir -p "$(dirname "$CHECKPOINT_ENDPOINT")"

echo ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py
python3 -u ${LEADERBOARD_ROOT}/leaderboard/leaderboard_evaluator.py \
  --scenarios=${SCENARIOS} \
  --routes=${ROUTES} \
  --repetitions=${REPETITIONS} \
  --track=${CHALLENGE_TRACK_CODENAME} \
  --checkpoint=${CHECKPOINT_ENDPOINT} \
  --agent=${TEAM_AGENT} \
  --agent-config=${TEAM_CONFIG} \
  --debug=${DEBUG_CHALLENGE} \
  --record=${RECORD_PATH} \
  --resume=${RESUME} \
  --port=${PORT} \
  --trafficManagerPort=${TM_PORT}
