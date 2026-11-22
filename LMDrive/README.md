# GraphPilot × LMDrive

This folder integrates **GraphPilot** (`SG10`: training-time scene-graph conditioning, graph-free test-time deployment) into [LMDrive](https://github.com/opendilab/LMDrive) (`LLaVA-v1.5-7B` + `ResNet-50` vision encoder).

During training (`SG10`), serialized ego-centric CARLA scene graphs are injected into the LLM text prompt (`samples["text_input"]`), while the Q-Former continues to receive the clean navigation instruction (`samples["nav_input"]`) so visual query extraction remains aligned with standard deployment. At test time, **no scene graphs or agent changes are required**: `SG10` models run directly with the unmodified upstream `lmdriver_agent.py`.

## Modified Files

Changes are split into two independent patches so you only apply what your workflow needs:

### `training.patch` — Training & Multi-Benchmark Evaluation

| File | Change |
|---|---|
| `LAVIS/lavis/datasets/builders/carla_dataset_builder.py` | Forwards `enable_scene_graph`, `scene_text_version`, `road_level`, and `actor_only` from dataset YAML config |
| `LAVIS/lavis/datasets/datasets/carla_dataset_llm.py` | Loads serialized scene graphs via `graphpilot`, formats prompt templates (`V1`/`V2`/`V3`), and keeps clean `nav_input` for Q-Former |
| `LAVIS/lavis/models/drive_models/drive.py` | Routes `samples.get("nav_input", samples["text_input"])` to Q-Former and supports `llm_pretrained_ckpt` |
| `LAVIS/lavis/projects/lmdrive/scene_graph_fine_tuning_nonotice.yaml` | **New.** `SG10` training config (default: `Actor-Only` + `Text` + `V3`) |
| `LAVIS/run_scene_graph_fine_tuning_nonotice.sh` | **New.** Example multi-GPU SLURM training launcher |
| `leaderboard/scripts/run_evaluation.sh` | Configurable `BENCHMARK` (`benchmark_tiny`, `benchmark_short`, `benchmark_long`), `REPETITIONS`, and ports |

### `data_collection.patch` — CARLA Scene-Graph Collection & Preprocessing *(optional)*

| File | Change |
|---|---|
| `leaderboard/team_code/base_agent.py` | Initializes `graphpilot.carla_sgg.SceneGraphGenerator` per route |
| `leaderboard/team_code/auto_pilot.py` | Extracts ego-centric `nx.MultiDiGraph` at 2 Hz and saves slimmed `scene_graph/%04d.pkl` |
| `tools/data_preprocessing/batch_rm_blocked_data.py` | Includes `scene_graph/%04d.pkl` when removing blocked frames |
| `tools/data_preprocessing/batch_recollect_data.py` | Keeps `scene_graph/%04d.pkl` frame indices synchronized during renumbering |
| `tools/data_preprocessing/batch_convert_scene_graph_data.py` | **New.** Wrapper around `graphpilot-convert` to generate `Full`, `Road-Level`, and `Actor-Only` `.txt`/`.json`/`.yaml` files |

All GraphPilot training flags (`enable_scene_graph`, `road_level`, `actor_only`) default to `False`, so upstream configs behave identically to original LMDrive.

---

## Setup

**1. Clone LMDrive at the tested commit**

```bash
git clone https://github.com/opendilab/LMDrive.git
cd LMDrive
git checkout 308d8da0b4ff3463b1649fe483a9b2c56b108189
```

Set up CARLA 0.9.10.1, the conda environment, and the upstream perception/LLM backbones (`LMDrive-vision-encoder-r50-v1.0/vision-encoder-r50.pth.tar` and `llava-v1.5-7b`) following the [official LMDrive README](https://github.com/opendilab/LMDrive#readme).

**2. Install the `graphpilot` package**

```bash
pip install -e /path/to/GraphPilot
```

---

## (a) CARLA Scene-Graph Collection & Conversion

If collecting routes in CARLA with `auto_pilot.py`:

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/LMDrive/data_collection.patch

# Option B: copy only the data-collection/preprocessing files
cp -r /path/to/GraphPilot/LMDrive/files/leaderboard/team_code .
cp -r /path/to/GraphPilot/LMDrive/files/tools .
```

1. Run upstream CARLA data collection (`data_collection/base_script.sh`). `auto_pilot.py` saves slimmed ego-centric `nx.MultiDiGraph` snapshots to `<route>/scene_graph/%04d.pkl` alongside `measurements/`, `rgb_*/`, and `lidar/`.
2. Run the standard LMDrive cleaning pipeline (`batch_stat_blocked_data.py` → `batch_rm_blocked_data.py` → `batch_recollect_data.py` → `batch_merge_*.py`). The patched scripts keep `scene_graph/%04d.pkl` synchronized when blocked frames are removed.
3. Batch-convert all `.pkl` graphs into `Full` (`scene_graph/`), `Road-Level` (`scene_graph_road/`), and `Actor-Only` (`scene_graph_actors/`) `.txt`/`.json`/`.yaml` files:

```bash
python tools/data_preprocessing/batch_convert_scene_graph_data.py /path/to/LMDrive/dataset --workers 16
```

---

## (b) Fine-Tuning (`SG10` / `SG00-FT`)

**1. Apply the training patch** (choose **one** option from the `LMDrive` root):

```bash
# Option A: git apply (recommended)
git apply /path/to/GraphPilot/LMDrive/training.patch

# Option B: copy only the training/eval files
cp -r /path/to/GraphPilot/LMDrive/files/LAVIS .
cp -r /path/to/GraphPilot/LMDrive/files/leaderboard/scripts .
```

**2. Configure paths and representation**

Edit `LAVIS/lavis/projects/lmdrive/scene_graph_fine_tuning_nonotice.yaml`:
- Update `preception_model_ckpt`, `llm_model`, `llm_pretrained_ckpt`, and `storage` (`train` and `val`) to point to your dataset containing `scene_graph/`, `scene_graph_road/`, and `scene_graph_actors/`.
- Select the desired GraphPilot configuration (both `train` and `val` splits):

| Setting | `enable_scene_graph` | `actor_only` | `road_level` | `scene_text_version` |
|---|:---:|:---:|:---:|---|
| **`SG10` Best (Actor-Only + Text + V3)** | `True` | `True` | `False` | `"v3"` |
| `SG10` Actor-Only + YAML + V2 | `True` | `True` | `False` | `"v2_yaml"` |
| `SG10` Road-Level + Text + V3 | `True` | `False` | `True` | `"v3"` |
| `SG10` Full Graph + YAML + V3 | `True` | `False` | `False` | `"v3_yaml"` |
| `SG00-FT` (graph-free fine-tuning baseline) | `False` | `False` | `False` | `"v3"` |

**3. Launch training**

```bash
cd LAVIS
# Multi-GPU via torchrun (8 GPUs, 5 epochs)
bash run.sh 8 lavis/projects/lmdrive/scene_graph_fine_tuning_nonotice.yaml

# Or submit via SLURM (after editing cluster paths in the script)
sbatch run_scene_graph_fine_tuning_nonotice.sh
```

---

## (c) Closed-Loop Evaluation (LangAuto)

Because `SG10` uses scene graphs **only during training**, trained checkpoints plug directly into `lmdrive_ckpt` in `leaderboard/team_code/lmdriver_config.py` and run with the unmodified `lmdriver_agent.py` (no scene-graph extraction at test time).

1. Update `lmdrive_ckpt`, `preception_model_ckpt`, and `llm_model` in `leaderboard/team_code/lmdriver_config.py`.
2. Evaluate across all three LangAuto route-length tracks (`3` seeds each):

```bash
for BENCHMARK in benchmark_tiny benchmark_short benchmark_long; do
    REPETITIONS=3 bash leaderboard/scripts/run_evaluation.sh $BENCHMARK
done
```
