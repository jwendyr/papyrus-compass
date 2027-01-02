# Papyrus Compass

Papyrus Compass refines local VC3D GrowPatch meshes for virtual unwrapping. It uses aligned CT and M7 surface predictions to correct the geometry of an existing mesh and exports TIFF XYZ and OBJ.

## Results on four preselected ATLAS-15k crops

The methods shared the same GrowPatch input, anchor, labels and scoring region. The resampling control uses the finer grid without the CT and M7 position correction.

| Evaluation radius | GrowPatch mean F1 | Resampling mean F1 | GrowPatch + Compass mean F1 |
| ---: | ---: | ---: | ---: |
| 76 voxels | 0.8898 | 0.8939 | 0.9412 |
| 152 voxels | 0.8076 | 0.8077 | 0.8539 |

Three crops improved at 76 voxels and two improved at 152 voxels. PHerc. 0483B regressed at both radii. PHerc. 0841 contributed the largest improvement at 76 voxels. This experiment measures geometric agreement with a labeled sheet. Reading accuracy and confirmed cross-sheet transition counts remain open.

[Per-crop results at 76 voxels](evidence/atlas15k-guided-holdout-results.json) · [Per-crop results at 152 voxels](evidence/atlas15k-guided-wide-followup.json)

![Same-coordinate CT slices for all four sites at 76 voxels. Teal is the reconstruction and dashed gold is the ATLAS target.](figures/atlas15k-guided-holdout-reference-xy.png)

[Surface textures at 76 voxels](figures/atlas15k-guided-holdout-surface.png) · [XY comparison at 152 voxels](figures/atlas15k-guided-wide-followup-xy.png) · [Surface textures at 152 voxels](figures/atlas15k-guided-wide-followup-surface.png)

## Reproduce the comparison

Use Python 3.14. These commands fetch the original CT and M7 arrays for the four selected locations and verify the hashes of the resulting crops. References and cached GrowPatch meshes are included. The experiment starts with those meshes and recomputes the refinement and scoring.

```sh
python -m pip install -r requirements-zarr.txt
python fetch_guided_wide_inputs.py --output wide-crops
python reproduce_guided_growpatch.py --crops wide-crops --references fixtures/references --output review-results --show-reference --case H-PHerc0846B fixtures/meshes/H-PHerc0846B --case H-PHerc0175B fixtures/meshes/H-PHerc0175B --case H-PHerc0483B fixtures/meshes/H-PHerc0483B --case H-PHerc0841 fixtures/meshes/H-PHerc0841
```

Set `--radius 152` and use a fresh output directory to reproduce the wider comparison. For a quick run, pass only one `--case` to both commands. The replay writes `scores.json`, `ct-xy.png`, and `ct-surface.png`.

To refine a mesh without label data, run `python refine_growpatch.py --help` for options taking an aligned crop or original Zarr arrays.

## CUDA and fast math experiment

A separate surface-propagation experiment on six PHerc. Paris 4 CT regions used an NVIDIA T4. The median of the six per-region warm-run medians was 0.729 s on CPU, 0.258 s on standard CUDA, and 0.237 s in the CUDA fast math mode. The measured stage included CT transfer, sampling, and mesh growth. Both CUDA modes produced vertex coordinates and validity masks identical to the CPU output on those six regions. Each mode was timed six times per region after warm-up, alternating the order. [Per-region timings and mismatch counts](evidence/cuda-paris4-propagation.json)

The experimental fast math mode keeps FP32 arithmetic and limits CT upload and filtering to the sampled region plus the required filter margin. The public GrowPatch refinement and ATLAS-15k replay documented here run on CPU.

## Data and license

Papyrus Compass code is MIT licensed. The reference coordinates come from [ATLAS-15k by Qualzz20](https://huggingface.co/datasets/Qualzz20/ATLAS-15k), revision `fabd0c5496d5584a5f4c5783ee60d471198e182f`, labeled MIT on the dataset card. The CT scans and M7 predictions come from Vesuvius Challenge Open Data and retain their source terms. The included TIFF XYZ meshes are cached outputs of VC3D GrowPatch. [Sources, patch IDs and anchors](fixtures/manifest.json) · [Crop hashes](evidence/atlas15k-guided-wide-inputs.json)

[Evaluation protocol and baseline settings](EVALUATION.md)
