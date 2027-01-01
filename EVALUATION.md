# Evaluation protocol

Four ATLAS-15k patches were selected before retrieving their label coordinates or evaluating either method on those patches. Selection used published metadata and a deterministic SHA-256 draw over eligible scan and patch IDs. Each site was on a separate scroll and outside the earlier refinement cohorts. The scans had already been studied in other experiments. [Selection manifest](evidence/selected-atlas-patches.json)

For each crop, the shared anchor was the nearest valid interior label node to the metadata center, subject to a 32-voxel per-axis limit. All variants reuse the same official-normal-grid VC3D GrowPatch baseline mesh. GrowPatch used 20-voxel grid spacing, eight generations, a 3×3 seed tangent estimated from M7, and RNG seed 49. The exact registered anchors, raw CT sources and M7 sources are in the fixture manifest. [Registered inputs](fixtures/manifest.json)

Compass projects the original mesh into the seed tangent frame and resamples at four-voxel spacing. The control stops after resampling and face filtering. Compass searches a bounded ±3 voxel depth neighborhood using CT and M7 evidence, smooths the selected offsets and applies the same face filter.

Scoring selects the mesh component nearest the anchor and weights mesh samples by triangle area. The evaluation clips samples at 76 or 152 voxels from the anchor. A four-voxel distance tolerance determines agreement with the labeled surface. The precision denominator uses tangential reference support. The wider comparison uses the same four sites and the same refining parameters except for the wider projected grid.

The package contains the original GrowPatch meshes so reviewers can replay the matched comparison without rebuilding upstream VC3D. The two radii have distinct archived score files. [76-voxel results](evidence/atlas15k-guided-holdout-results.json) · [152-voxel results](evidence/atlas15k-guided-wide-followup.json)
