# GraphPilot × SimLingo

This folder integrates **GraphPilot** (`SG10`: training-time scene-graph conditioning, graph-free test-time deployment) into [SimLingo](https://github.com/RenzKa/simlingo) (`InternVL2-1B` with LoRA + trainable vision encoder).

During training (`SG10`), serialized ego-centric CARLA scene graphs are injected into SimLingo's driving user prompt alongside current speed and the navigation command, while keeping VQA, commentary, and Action Dreaming supervision unchanged. At test time, **no scene graphs or agent changes are required**: `SG10` checkpoints run directly with the unmodified upstream `team_code/agent_simlingo.py` and `start_eval_simlingo.py` on Bench2Drive.

> [!NOTE]
> Unlike LMDrive and BEVDriver, `team_code/` in `RenzKa/simlingo` is located directly at the repository root (`simlingo/team_code/`) rather than under `leaderboard/team_code/`.

## Modified Files

Changes are split into two independent patches so you only apply what your workflow needs:

### `training.patch` — Training & Hydra Configuration

| File | Change |
|---|---|
| `simlingo_training/config.py` | Adds `scene_text_version`, `road_level`, `actor_only`, optional `augment_dataset` paths, `num_nodes`, and `accumulate_grad_batches` |
| `simlingo_training/train.py` | Forwards `num_nodes` and `accumulate_grad_batches` to PyTorch Lightning `Trainer` |
| `simlingo_training/dataloader/dataset_base.py` | Resolves precomputed scene-graph files via `graphpilot` when `scene_text_version` is set, and rewrites portable dataset bucket paths |
| `simlingo_training/dataloader/dataset_driving.py` | Formats scene-graph-conditioned driving prompts (`V1`/`V2`/`V3`) via `graphpilot` and adds Laplace-smoothed prompt mixing |
| `simlingo_training/config/experiment/scene_graph_fine_tuning.yaml` | **New.** Hydra `SG10` experiment config (default: `Actor-Only` + `JSON` + `V2`) |
| `simlingo_training/train_scene_graph_fine_tuning.sh` | **New.** Single/multi-node SLURM training launcher |

### `data_collection.patch` — CARLA Scene-Graph Collection & Conversion *(optional)*

| File | Change |
|---|---|
| `team_code/data_agent.py` | Hooks `graphpilot.carla_sgg.sgg.SGG` into PDM-Lite `DataAgent` to save synchronized `scene_graph/%04d.pkl` files |
| `collect_dataset_slurm.py` | Adds repository root to `PYTHONPATH` and `.inprogress` lock-directory coordination across SLURM workers |
| `collect_dataset_local.py` | **New.** Sequential local CARLA route collection script without SLURM |
| `tools/batch_convert_scene_graph_data.py` | **New.** Wrapper around `graphpilot-convert` supporting `--root`, `--roots-file`, `--deep`, `--workers`, and `--no-skip-existing` |

By default `scene_text_version` is `""` (empty), so upstream SimLingo configs behave identically to the original repository.

---

## Setup

**1. Clone SimLingo at the tested commit**

```bash
git clone https://github.com/RenzKa/simlingo.git
cd simlingo
git checkout 743b243afd6cf5ff51b9fa1f8cac86f22d569684
```

Set up CARLA 0.9.15, Bench2Drive, and the `simlingo` conda environment following the [official SimLingo README](https://github.com/RenzKa/simlingo#readme).

**2. Install the `graphpilot` package**

```bash
pip install -e /path/to/GraphPilot
```

---

## (a) CARLA Scene-Graph Collection & Conversion

If collecting routes in CARLA with PDM-Lite (`team_code/data_agent.py`):

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/SimLingo/data_collection.patch

# Option B: copy only the data-collection/conversion files
cp /path/to/GraphPilot/SimLingo/files/collect_dataset_*.py .
cp -r /path/to/GraphPilot/SimLingo/files/team_code .
cp -r /path/to/GraphPilot/SimLingo/files/tools .
```

1. Update `code_root` and `carla_root` (and `username` / `default_partition` for SLURM) in `collect_dataset_slurm.py` or `collect_dataset_local.py`, then collect routes (`sbatch 0_run_collect_dataset_slurm.sh` or `python collect_dataset_local.py`). Each route stores raw ego-centric graphs in `<route>/scene_graph/%04d.pkl`.
2. Clean failed/infraction runs as in upstream SimLingo (`dataset_generation/delete_failed_runs.py` and `dataset_generation/delete_infraction_routes.py`).
3. Recursively convert all `.pkl` graphs across the nested SimLingo route tree into `Full` (`%04d.*`), `Road-Level` (`%04d_road_level.*`), and `Actor-Only` (`%04d_actor_only.*`) `.txt`/`.json`/`.yaml` files:

```bash
python tools/batch_convert_scene_graph_data.py \
    --root database/simlingo_dataset --deep --workers 16
```

---

## (b) Fine-Tuning (`SG10` / `SG00-FT`)

**1. Apply the training patch** (choose **one** option from the `simlingo` root):

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/SimLingo/training.patch

# Option B: copy only the training files
cp -r /path/to/GraphPilot/SimLingo/files/simlingo_training .
```

**2. Configure paths and representation**

Edit `simlingo_training/config/experiment/scene_graph_fine_tuning.yaml`:
- Update `data_path`, `bucket_path`, and `checkpoint` (pretrained SimLingo checkpoint).
- Select the desired GraphPilot configuration:

| Setting | `actor_only` | `road_level` | `scene_text_version` |
|---|:---:|:---:|---|
| **`SG10` Best (Actor-Only + JSON + V2)** | `True` | `False` | `"v2_json"` |
| `SG10` Actor-Only + Text + V2 | `True` | `False` | `"v2"` |
| `SG10` Actor-Only + Text + V3 | `True` | `False` | `"v3"` |
| `SG10` Actor-Only + YAML + V2 | `True` | `False` | `"v2_yaml"` |
| `SG00-FT` (graph-free fine-tuning baseline) | `False` | `False` | `""` |

**3. Launch training**

```bash
# Direct single-node launch (8 GPUs, 2 epochs)
python -u simlingo_training/train.py experiment=scene_graph_fine_tuning

# Or submit via SLURM (supports single- or multi-node jobs)
sbatch simlingo_training/train_scene_graph_fine_tuning.sh scene_graph_fine_tuning
```

If using DeepSpeed Stage 2 (`strategy: deepspeed_stage_2`), consolidate the saved checkpoint directory into a single `pytorch_model.pt` file before evaluation using DeepSpeed's `zero_to_fp32.py` (as in upstream SimLingo).

---

## (c) Closed-Loop Evaluation (Bench2Drive)

Because `SG10` uses scene graphs **only during training**, fine-tuned checkpoints evaluate directly with the unmodified upstream `team_code/agent_simlingo.py` and `start_eval_simlingo.py` across the 220 Bench2Drive routes:

1. Point `configs[0]["checkpoint"]`, `repo_root`, `out_root`, and `carla_root` in `start_eval_simlingo.py` to your consolidated `pytorch_model.pt` checkpoint and environment paths.
2. Run `python start_eval_simlingo.py` and aggregate final Bench2Drive Driving Score (DS) and Success Rate (SR) with `Bench2Drive/tools/merge_route_json.py`.
