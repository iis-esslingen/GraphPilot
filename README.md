<div align="center">

# GraphPilot: Grounded Scene Graph Conditioning for Language-Based Autonomous Driving

## WACV 2027

[![arXiv](https://img.shields.io/badge/arXiv-2511.11266-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2511.11266)

[**Fabian Schmidt**](https://rl.uni-freiburg.de/people/schmidt)<sup>1,2</sup> · [**Markus Enzweiler**](https://markus-enzweiler.de/)<sup>1</sup> · [**Abhinav Valada**](https://rl.uni-freiburg.de/people/valada)<sup>2</sup>

<sup>1</sup> **Esslingen University of Applied Sciences** · <sup>2</sup> **University of Freiburg**

---

</div>

## 📢 Updates
- **[2026/11]** Released the standalone `graphpilot` Python package and integrations for **LMDrive**, **BEVDriver**, and **SimLingo**. **SpaceDrive** follows soon.
- **[2026/10]** *GraphPilot* has been accepted to **WACV 2027**!
- **[2025/11]** Paper released on arXiv!

---

## 💡 Overview

Language-conditioned end-to-end planners map sensor streams and navigation commands directly to trajectories through a pretrained LLM/VLM, yet lack explicit relational grounding of surrounding traffic participants and map topology. **GraphPilot** injects ego-centric scene graphs directly into the LLM prompt without architectural changes or extra trainable adapters:

- 🧠 **Training-only conditioning (`SG10`)** provides serialized scene graphs exclusively during fine-tuning while keeping visual token extraction (`Q-Former`) conditioned on the clean navigation command—acting as relational privileged supervision with **zero test-time latency or perception overhead** (`56.9 ms` median per step, unchanged from baseline).
- 🎯 **Hierarchical graph abstraction** distills dense lane-level CARLA graphs (**Full**) into **Road-Level** and compact **Actor-Only** graphs (`~10×` fewer tokens), avoiding attention dilution while preserving critical agent interactions.
- 📝 **Structured serialization & prompt templates** format ego-centric graphs as natural-language triples (**Text**), **JSON**, **YAML**, or **Free-form** prose across progressive prompt scaffolds (**V1–V3**).

All shared scene-graph extraction, abstraction, serialization, and prompt-building utilities live in the standalone `graphpilot` package, while each planner folder provides minimal patches on top of the official upstream repository.

## 🚗 Supported Planners

Every planner has its own folder with a step-by-step guide, minimal `git apply` patches, and the modified files:

| Planner | Backbone | Benchmark | Best `SG10` Representation | Code |
|---|---|---|---|---|
| [LMDrive](https://github.com/opendilab/LMDrive) | LLaVA-v1.5-7B + ResNet-50 | LangAuto (CARLA) | Actor-Only · Text · V3 | [`LMDrive/`](LMDrive) |
| [BEVDriver](https://github.com/intelligent-vehicles/BEVDriver) | LLaMA-7B (LoRA) + BEV Encoder | LangAuto (CARLA) | Actor-Only · YAML · V2 | [`BEVDriver/`](BEVDriver) |
| [SimLingo](https://github.com/RenzKa/simlingo) | InternVL2-1B (LoRA) | Bench2Drive (CARLA) | Actor-Only · JSON · V2 | [`SimLingo/`](SimLingo) |
| [SpaceDrive](https://github.com/zhengchengqian/SpaceDrive) | Qwen2.5-VL-7B (LoRA) + 3D PE | nuScenes (open-loop) | Actor-Only · Text | coming soon |

## 📊 Results

**LangAuto** (closed-loop, CARLA; mean ± std over 3 seeds across Tiny, Short, and Long tracks):

| Planner | Setting | Tiny DS ↑ | Short DS ↑ | Long DS ↑ | **Mean DS ↑** | Mean RC ↑ | Mean IS ↑ |
|---|---|---|---|---|---|---|---|
| LMDrive | `SG00-PT` (official) | 60.7 | 41.3 | 26.8 | 42.9 ± 2.3 | 54.8 | 0.80 |
| LMDrive | `SG00-FT` (5-epoch baseline) | 58.0 | 41.7 | 25.0 | 41.5 ± 2.0 | 48.2 | 0.88 |
| **LMDrive** | **+ GraphPilot (`SG10`)** | **72.6** | **52.9** | **29.9** | **51.8 ± 1.8** | **59.4** | **0.86** |
| BEVDriver | `SG00-PT` (official) | **63.2** | 42.2 | 28.7 | 44.7 ± 2.0 | 49.7 | **0.90** |
| BEVDriver | `SG00-FT` (5-epoch baseline) | 55.8 | 62.3 | 28.8 | 48.9 ± 2.3 | 56.4 | 0.86 |
| **BEVDriver** | **+ GraphPilot (`SG10`)** | 58.8 | **71.7** | **37.7** | **56.1 ± 1.0** | **64.1** | 0.87 |

**Bench2Drive** (closed-loop, CARLA; 220 multi-ability routes) and **nuScenes** (open-loop validation):

| Benchmark | Method | Setting | Key Metrics |
|---|---|---|---|
| Bench2Drive | SimLingo | `SG00-PT` → **+ GraphPilot (`SG10`)** | DS ↑: `87.4` → **`88.9`** · SR ↑: `0.72` → **`0.73`** |
| nuScenes | SpaceDrive | `SG00-PT` / `SG00-FT` → **+ GraphPilot (`SG10`)** | Overall ↓: `0.621` / `0.658` → **`0.581`** · Inter ↓: `1.315` → **`1.192`** |

## 🚀 Getting Started

### 1. Install the standalone `graphpilot` library

```bash
git clone https://github.com/iis-esslingen/GraphPilot.git
cd GraphPilot
pip install -e .
```

You can use `graphpilot` directly in Python or via its CLI to abstract, serialize, and format scene graphs:

```python
from networkx.readwrite import json_graph
from graphpilot import (
    abstract_structural_object_nodes,
    format_scene_graph_prompt,
    load_scene_graph,
    scene_graph_to_prompt_short,
    slim_graph,
)
from graphpilot.carla_sgg.sgg_abstractor import process_to_junction_rsv2

G = process_to_junction_rsv2(load_scene_graph("route_00/scene_graph/0042.pkl"))
G_actor = slim_graph(json_graph.node_link_data(abstract_structural_object_nodes(G)), drop_lane_lane_rels=True)
sg_text = scene_graph_to_prompt_short(G_actor)
prompt = format_scene_graph_prompt("Turn left at the next intersection.", sg_text, scene_text_version="v3")
```

```bash
# Batch-convert raw CARLA scene_graph/*.pkl routes into Full / Road-Level / Actor-Only (.txt, .json, .yaml)
graphpilot-convert /path/to/dataset --workers 16
```

### 2. Patch, train, and evaluate a supported planner

- **Fine-tune with GraphPilot (`SG10`):** Clone the upstream planner at its tested commit, apply `training.patch` (and optionally `data_collection.patch` to extract CARLA scene graphs), and launch training with the provided config:

```bash
git clone <planner-repository> && cd <planner>
git checkout <tested-commit>
git apply /path/to/GraphPilot/<Planner>/training.patch
```

- **Evaluate `SG10` models (zero test-time overhead):** Because `SG10` uses scene graphs only during training, trained checkpoints plug directly into the unmodified upstream evaluation agent (`lmdriver_agent.py`, `bevdriver_agent.py`, or `agent_simlingo.py`).

All GraphPilot flags are **off by default**, so patched repositories still reproduce the original planners unchanged. See the per-planner guides for exact commits, configs, and commands:

- [LMDrive guide](LMDrive/README.md)
- [BEVDriver guide](BEVDriver/README.md)
- [SimLingo guide](SimLingo/README.md)

## 📁 Repository Structure

```text
GraphPilot/
├── graphpilot/                  # Standalone Python package (pip install -e .)
│   ├── abstraction.py           # Full / Road-Level / Actor-Only + controlled noise corruption
│   ├── serialization.py         # Text / JSON / YAML / Free-form & V3 structured parser
│   ├── prompts.py               # Prompt templates V1, V2, V3 (+ v3_empty, v3_no-relations)
│   ├── io.py                    # Scene-graph file & legacy-compatible pickle loaders
│   ├── vocab.py                 # Canonical actor classes & predicate priority orderings
│   ├── carla_sgg/               # CARLA world -> ego-centric NetworkX MultiDiGraph extractor
│   └── scripts/                 # `graphpilot-convert` multiprocessing CLI
├── LMDrive/
│   ├── README.md                # Setup, SG10 fine-tuning, evaluation & CARLA collection guide
│   ├── training.patch           # Minimal patch for training & LangAuto evaluation
│   ├── data_collection.patch    # Optional patch for CARLA scene-graph extraction
│   └── files/                   # Modified files mirroring upstream LMDrive paths
├── BEVDriver/
│   ├── README.md                # Setup, SG10 fine-tuning, evaluation & CARLA collection guide
│   ├── training.patch           # Minimal patch for training & LangAuto evaluation
│   ├── data_collection.patch    # Optional patch for CARLA scene-graph extraction
│   └── files/                   # Modified files mirroring upstream BEVDriver paths
└── SimLingo/
    ├── README.md                # Setup, SG10 fine-tuning, evaluation & CARLA collection guide
    ├── training.patch           # Minimal patch for training & Hydra configuration
    ├── data_collection.patch    # Optional patch for CARLA scene-graph extraction
    └── files/                   # Modified files mirroring upstream SimLingo paths
```

## 📝 Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{schmidt2027graphpilot,
  title     = {GraphPilot: Grounded Scene Graph Conditioning for Language-Based Autonomous Driving},
  author    = {Schmidt, Fabian and Enzweiler, Markus and Valada, Abhinav},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

GraphPilot builds on the official implementations of [LMDrive](https://github.com/opendilab/LMDrive), [BEVDriver](https://github.com/intelligent-vehicles/BEVDriver), [SimLingo](https://github.com/RenzKa/simlingo), and [SpaceDrive](https://github.com/zhengchengqian/SpaceDrive), and adapts CARLA scene-graph extraction rules from [carla_scene_graphs](https://github.com/less-lab-uva/carla_scene_graphs) (Woodlief et al.). We thank the authors for releasing their code and models.

This work has been funded by the BMFTR under support code 13FH544KB2 (ADRIVE-GPT). The authors thank the DACHS data analysis cluster, hosted at Esslingen University and co-funded by the MWK within the DFG's "Großgeräte der Länder" program, for providing the computational resources necessary for this research.

## ⚖️ License

This repository is released under the [Apache License 2.0](LICENSE). Modified files in [`LMDrive/`](LMDrive), [`BEVDriver/`](BEVDriver), and [`SimLingo/`](SimLingo) derive from their respective Apache-2.0 upstream repositories (with LAVIS components under BSD-3-Clause and Carla Garage dataloader utilities under MIT), and every GraphPilot modification is marked with `[GraphPilot]`. [`graphpilot/carla_sgg/`](graphpilot/carla_sgg) adapts components from [`less-lab-uva/carla_scene_graphs`](https://github.com/less-lab-uva/carla_scene_graphs) (GPL-3.0); please observe upstream license terms if redistributing the CARLA online extractor.
