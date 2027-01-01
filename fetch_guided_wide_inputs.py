"""Fetch the pinned full CT and M7 crops used for the wider-area replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from atlas_input_hash import content_hash
from zarr_inputs import read_roi


def main():
    root = Path(__file__).resolve().parent
    fixtures = root / "fixtures"
    cases = json.loads((fixtures / "manifest.json").read_text())["cases"]
    wide = json.loads((root / "evidence/atlas15k-guided-wide-inputs.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=tuple(wide), help="Defaults to all four wide cases.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.case or wide:
        destination = args.output / f"{name}.npz"
        if destination.is_file():
            if content_hash(destination) != wide[name]:
                raise ValueError(f"Existing crop hash mismatch: {destination}")
            print(f"Verified existing {name}", flush=True)
            continue
        case = cases[name]
        arrays = dict(anchor_zyx=np.asarray(case["anchor_zyx"]), id=case["atlas_id"],
                      voxel_um=case["voxel_um"])
        for channel, source in (("ct", case["scan"]), ("m7", case["m7"])):
            arrays[channel] = read_roi(source, arrays["anchor_zyx"], 384)
        temporary = destination.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **arrays)
        if content_hash(temporary) != wide[name]:
            raise ValueError(f"Downloaded crop hash mismatch: {temporary}")
        temporary.replace(destination)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
