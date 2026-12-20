| Fig | Panel | micro-sam2 Hiera-U AIS (t / s / l; Fig 6: s) | best baseline | micro-sam2 - best | |
|---|---|---|---|---|---|
| 2 | label_free_cells ID | hvit_t 0.469 / hvit_s 0.521 / hvit_l 0.614 | micro-sam 0.496 | +0.118 | ahead |
| 2 | label_free_cells OOD | hvit_t 0.250 / hvit_s 0.275 / hvit_l 0.326 | CellposeSAM 0.323 | +0.004 | ahead |
| 2 | fluorescence_nuclei ID | hvit_t 0.622 / hvit_s 0.610 / hvit_l 0.639 | CellposeSAM 0.547 | +0.092 | ahead |
| 2 | fluorescence_nuclei OOD | hvit_t 0.508 / hvit_s 0.523 / hvit_l 0.508 | Cellpose3 0.568 | -0.060 | BEHIND |
| 2 | histopathology_nuclei ID | hvit_t 0.434 / hvit_s 0.446 / hvit_l 0.467 | CellViT++ 0.466 | +0.001 | ahead |
| 2 | histopathology_nuclei OOD | hvit_t 0.334 / hvit_s 0.333 / hvit_l 0.352 | CellposeSAM 0.330 | +0.022 | ahead |
| 2 | fluorescence_cells ID | hvit_t 0.425 / hvit_s 0.468 / hvit_l 0.505 | CellposeSAM 0.550 | -0.045 | BEHIND |
| 2 | fluorescence_cells OOD | hvit_t 0.364 / hvit_s 0.352 / hvit_l 0.422 | CellposeSAM 0.370 | +0.052 | ahead |
| 3 | fluorescence_cells ID | hvit_t 0.475 / hvit_s 0.499 / hvit_l 0.539 | CellposeSAM 0.379 | +0.160 | ahead |
| 3 | fluorescence_cells OOD | hvit_t 0.365 / hvit_s 0.372 / hvit_l 0.392 | FOCUS-3D 0.395 | -0.003 | BEHIND |
| 3 | fluorescence_nuclei ID | hvit_t 0.417 / hvit_s 0.404 / hvit_l 0.454 | CellposeSAM 0.333 | +0.121 | ahead |
| 3 | fluorescence_nuclei OOD | hvit_t 0.369 / hvit_s 0.357 / hvit_l 0.419 | CellposeSAM 0.364 | +0.055 | ahead |
| 3 | em_neurites ID (lower better) | hvit_t 0.491 / hvit_s 0.477 / hvit_l 0.528 | SegNeuron 0.482 | -0.046 | BEHIND |
| 3 | em_neurites OOD (lower better) | hvit_t 0.535 / hvit_s 0.608 / hvit_l 0.720 | SegNeuron 0.545 | -0.175 | BEHIND |
| 6 | em_mito ID | hvit_s 0.571 | MitoNet 0.421 | +0.151 | ahead |
| 6 | em_mito OOD | hvit_s 0.250 | MitoNet 0.209 | +0.041 | ahead |
| 6 | em_nuclei ID | hvit_s 0.788 | NucleoNet 0.316 | +0.472 | ahead |
| 6 | em_nuclei OOD | hvit_s 0.691 | NucleoNet 0.519 | +0.172 | ahead |
