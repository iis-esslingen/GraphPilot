# GraphPilot × BEVDriver

This folder integrates **GraphPilot** (`SG10`: training-time scene-graph conditioning, graph-free test-time deployment) into [BEVDriver](https://github.com/intelligent-vehicles/BEVDriver) (`LLaMA-7B` with LoRA + multi-camera/LiDAR BEV encoder).

During training (`SG10`), serialized ego-centric CARLA scene graphs are injected into the LLM text prompt (`samples["text_input"]`), while the Q-Former continues to receive the clean navigation instruction (`samples["nav_input"]`). At test time, **no scene graphs or agent changes are required**: `SG10` models run directly with the unmodified upstream `bevdriver_agent.py`.

> [!NOTE]
> Upstream `intelligent-vehicles/BEVDriver` places its codebase inside a nested `BEVDriver/` subdirectory (`<git-root>/BEVDriver/LAVIS`, `<git-root>/BEVDriver/leaderboard`, etc.). Both `*.patch` and `files/` match the outer `<git-root>` layout so `git apply` and `cp -r` work directly from the cloned repository root.

## Modified Files

Changes are split into two independent patches:

### `training.patch` — Training & Multi-Benchmark Evaluation

| File (relative to `<git-root>`) | Change |
|---|---|
| `BEVDriver/LAVIS/lavis/datasets/builders/carla_dataset_builder.py` | Forwards `enable_scene_graph`, `scene_text_version`, `road_level`, and `actor_only` from dataset YAML config |
| `BEVDriver/LAVIS/lavis/datasets/datasets/carla_dataset_llm.py` | Loads serialized scene graphs via `graphpilot`, formats prompt templates (`V1`/`V2`/`V3`), and keeps clean `nav_input` for Q-Former |
| `BEVDriver/LAVIS/lavis/models/drive_models/drive.py` | Routes `samples.get("nav_input", samples["text_input"])` to Q-Former, fixes `after_texts[j]` tokenization in `prompt_wrap`, and supports `llm_pretrained_ckpt` |
| `BEVDriver/LAVIS/lavis/projects/bevdriver/scene_graph_fine_tuning.yaml` | **New.** `SG10` training config (default: `Actor-Only` + `YAML` + `V2`) |
| `BEVDriver/LAVIS/run_scene_graph_fine_tuning.sh` | **New.** Example multi-GPU SLURM training launcher |
| `BEVDriver/leaderboard/scripts/run_evaluation.sh` | Configurable `BENCHMARK` (`benchmark_tiny`, `benchmark_short`, `benchmark_long`), `REPETITIONS`, and ports |

### `data_collection.patch` — CARLA Scene-Graph Collection & Preprocessing *(optional)*

| File (relative to `<git-root>`) | Change |
|---|---|
| `BEVDriver/leaderboard/team_code/base_agent.py` | Initializes `graphpilot.carla_sgg.SceneGraphGenerator` per route |
| `BEVDriver/leaderboard/team_code/auto_pilot.py` | Extracts ego-centric `nx.MultiDiGraph` at 2 Hz and saves slimmed `scene_graph/%04d.pkl` |
| `BEVDriver/tools/data_preprocessing/batch_rm_blocked_data.py` | Includes `scene_graph/%04d.pkl` when removing blocked frames |
| `BEVDriver/tools/data_preprocessing/batch_recollect_data.py` | Keeps `scene_graph/%04d.pkl` frame indices synchronized during renumbering |
| `BEVDriver/tools/data_preprocessing/batch_convert_scene_graph_data.py` | **New.** Wrapper around `graphpilot-convert` to generate `Full`, `Road-Level`, and `Actor-Only` `.txt`/`.json`/`.yaml` files |

All GraphPilot training flags (`enable_scene_graph`, `road_level`, `actor_only`) default to `False`, so upstream configs behave identically to original BEVDriver.

---

## Setup

**1. Clone BEVDriver at the tested commit**

```bash
git clone https://github.com/intelligent-vehicles/BEVDriver.git
cd BEVDriver
git checkout 73410635d88505832379e121d52ea0b45d7d5ad5
```

Set up CARLA 0.9.10.1, the conda environment, and the upstream BEV/LLM backbones (`BEV_encoder_model/last.pth.tar` and `llama-7b`) following the [official BEVDriver README](https://github.com/intelligent-vehicles/BEVDriver#readme).

**2. Install the `graphpilot` package**

```bash
pip install -e /path/to/GraphPilot
```

---

## (a) CARLA Scene-Graph Collection & Conversion

If collecting routes in CARLA with `auto_pilot.py` (run patch from the outer `<git-root>`):

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/BEVDriver/data_collection.patch

# Option B: copy only the data-collection/preprocessing files
cp -r /path/to/GraphPilot/BEVDriver/files/BEVDriver/leaderboard/team_code BEVDriver/leaderboard/
cp -r /path/to/GraphPilot/BEVDriver/files/BEVDriver/tools BEVDriver/
```

1. Run upstream CARLA data collection from the inner `BEVDriver/` folder (`data_collection/base_script.sh`). `auto_pilot.py` saves slimmed ego-centric `nx.MultiDiGraph` snapshots to `<route>/scene_graph/%04d.pkl`.
2. Run the standard BEVDriver cleaning pipeline (`batch_stat_blocked_data.py` → `batch_rm_blocked_data.py` → `batch_recollect_data.py` → `batch_merge_*.py`).
3. Batch-convert all `.pkl` graphs into `Full` (`scene_graph/`), `Road-Level` (`scene_graph_road/`), and `Actor-Only` (`scene_graph_actors/`) `.txt`/`.json`/`.yaml` files:

```bash
cd BEVDriver
python tools/data_preprocessing/batch_convert_scene_graph_data.py /path/to/dataset --workers 16
```

---

## (b) Fine-Tuning (`SG10` / `SG00-FT`)

**1. Apply the training patch** (run from the outer `<git-root>`):

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/BEVDriver/training.patch

# Option B: copy only the training/eval files
cp -r /path/to/GraphPilot/BEVDriver/files/BEVDriver/LAVIS BEVDriver/
cp -r /path/to/GraphPilot/BEVDriver/files/BEVDriver/leaderboard/scripts BEVDriver/leaderboard/
```

**2. Configure paths and representation**

Edit `BEVDriver/LAVIS/lavis/projects/bevdriver/scene_graph_fine_tuning.yaml`:
- Update `encoder_model_ckpt`, `llm_model`, `llm_pretrained_ckpt`, and `storage` (`train` and `val`) to point to your 8-town training dataset (`Towns 1–7, 10`) containing `scene_graph/`, `scene_graph_road/`, and `scene_graph_actors/`.
- Select the desired GraphPilot configuration (both `train` and `val` splits):

| Setting | `enable_scene_graph` | `actor_only` | `road_level` | `scene_text_version` |
|---|:---:|:---:|:---:|---|
| **`SG10` Best (Actor-Only + YAML + V2)** | `True` | `True` | `False` | `"v2_yaml"` |
| `SG10` Actor-Only + Text + V2 | `True` | `True` | `False` | `"v2"` |
| `SG10` Actor-Only + Text + V3 | `True` | `True` | `False` | `"v3"` |
| `SG10` Road-Level + YAML + V2 | `True` | `False` | `True` | `"v2_yaml"` |
| `SG00-FT` (graph-free fine-tuning baseline) | `False` | `False` | `False` | `"v2_yaml"` |

**3. Launch training**

```bash
cd BEVDriver/LAVIS
# Multi-GPU via torchrun (8 GPUs, 5 epochs)
bash run.sh 8 lavis/projects/bevdriver/scene_graph_fine_tuning.yaml

# Or submit via SLURM (after editing cluster paths in the script)
sbatch run_scene_graph_fine_tuning.sh
```

---

## (c) Closed-Loop Evaluation (LangAuto)

Because `SG10` uses scene graphs **only during training**, trained checkpoints plug directly into `lmdrive_ckpt` in `BEVDriver/leaderboard/team_code/bevdriver_config.py` and run with the unmodified `bevdriver_agent.py` (no scene-graph extraction at test time).

1. Update `lmdrive_ckpt`, `encoder_model_ckpt`, and `llm_model` in `BEVDriver/leaderboard/team_code/bevdriver_config.py`.
2. Evaluate across all three LangAuto route-length tracks (`3` seeds each) from the inner `BEVDriver/` folder:

```bash
cd BEVDriver
for BENCHMARK in benchmark_tiny benchmark_short benchmark_long; do
    REPETITIONS=3 bash leaderboard/scripts/run_evaluation.sh $BENCHMARK
done
```
