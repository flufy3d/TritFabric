# Third-party assets

Nothing is vendored yet. This file records upstream sources and licenses.

| Asset | Source | License | Use |
|---|---|---|---|
| Bonsai 2.5 27B | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` | Apache-2.0 | model weights |
| QSA graft | `sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF` | Apache-2.0 | indexers + GGUF |
| QSA engine patch | same repo, `patches/bonsai-qsa-engine.patch` | MIT | reference kernel |
| PrismML llama.cpp | `PrismML-Eng/llama.cpp` (`prism`) | MIT | QSA reference engine |
| llama.cpp fork | `flufy3d/llama.cpp` | MIT | **maintained host runtime base; may be customized** |
| 1768 board shell | `flufy3d/MS-FPGA1768-Hardware-Lab` | MIT | PCIe/DDR shell |

The `flufy3d/llama.cpp` fork is maintained by this project and is the intended
host runtime base. Changes for QSA/MTP/FPGA FFN should live as small patches or
clearly marked commits so upstream merges remain possible. Record the exact fork
commit and patch SHA in every experiment report.

Do not commit model weights. If a patch or submodule is added, record the exact
commit SHA and license in this file and in `docs/plan.md`.
