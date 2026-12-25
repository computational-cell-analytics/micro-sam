"""Write the pool tasks of the EM neurite tests of the Hiera-U cells decoders with the two neurite parameter sets.

The sets come from 'reselect_dense_neurites.py': '<tuning session>/dense_neurites' (selected on the six neurite
tuning volumes) and '<tuning session>/dense_neurites_tem' (selected on the serial-section TEM tuning volumes). Each
task is the final test task of the decoder for the volume (same frozen code copy, crops, checkpoint and mode, AIS),
with the other parameter file and its own experiment folder:

- 'neurite_params': all twelve neurite test volumes with 'dense_neurites' -> 'test/<decoder>/p1_99.5_neurite_params'
- 'neurite_tem': the serial-section TEM volumes (TEM) with 'dense_neurites_tem' -> 'test/<decoder>/p1_99.5_neurite_tem'

The final tasks are read from the task file of the pool as it was before these tests were added. The lists are
printed per set and decoder group; append them to 'tasks.tsv' of the pool to run them, and copy 'checkpoints' of
'test/<decoder>/p1_99.5' into the new experiment folders first.

    python make_neurite_test_tasks.py <output folder>
"""

import os
import re
import sys

HIERA_U = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/final_evaluation/manuscript/automatic/hiera_u"
POOL = "/mnt/vast-nhr/projects/cidas/cca/experiments/micro_sam2/experiments/baselines_2d/control"
FINAL_TASKS = os.path.join(POOL, "tasks.before_neurite_params_20261219.tsv")
NEURITES = [
    "cremi", "fafb", "hemibrain", "liconn", "snemi", "zebrafinch_j0126",
    "humanneurons", "ionsem", "isbi2012", "microns_basil", "nisb", "synapseweb",
]
# The serial-section TEM test volumes (the others are FIB-SEM, SBEM, ATUM-SEM, expansion or X-ray volumes).
TEM = ["cremi", "fafb", "isbi2012", "synapseweb", "microns_basil"]
DECODERS = {
    "hvit_l_cells_p1_99.5_03d1a9ce": "hiera_u_hvit_l_cells_epoch76_03d1a9ce",
    "hvit_s_cells_p1_99.5_10f25e42": "hiera_u_hvit_s_cells_epoch70_10f25e42",
    "hvit_t_cells_p1_99.5_d922e2b3": "hiera_u_hvit_t_cells_epoch57_d922e2b3",
}
SETS = {"neurite_params": ("dense_neurites", NEURITES), "neurite_tem": ("dense_neurites_tem", TEM)}
# The output files: the large decoder was run first, the two small ones together.
FILES = {"hvit_l": "tasks_{name}.tsv", "hvit_s": "tasks_{name}_small_decoders.tsv",
         "hvit_t": "tasks_{name}_small_decoders.tsv"}
TAG = re.compile(r"(.+?)__decoder_test__(hvit_[tsl]_cells_p1_99.5_[0-9a-f]+)(?:_seedfix_border|_seedfix_search)?"
                 r"(__s\d+of\d+|__merge)?(__swds)?$")


def final_tasks():
    """The final test tasks (tag, dependencies, command) of the decoders on the neurite volumes."""
    tasks = []
    with open(FINAL_TASKS) as f:
        for line in f:
            tag, deps, command = line.rstrip("\n").split("\t", 2)
            match = TAG.match(tag)
            if match is None or match.group(1) not in NEURITES or match.group(2) not in DECODERS:
                continue
            # The small decoders ran synapseweb again on the downscaled copy ('__swds'): these are their final runs.
            is_small = not match.group(2).startswith("hvit_l")
            if match.group(1) == "synapseweb" and is_small and match.group(4) is None:
                continue
            tasks.append((tag, deps, command))
    return tasks


def new_tag(tag, name):
    """The tag of a final task for the parameter set 'name'."""
    dataset, decoder, shard, _ = TAG.match(tag).groups()
    return f"{dataset}__decoder_test__{decoder}_{name}{shard or ''}"


def main():
    output = sys.argv[1]
    os.makedirs(output, exist_ok=True)
    lists = {}
    for tag, deps, command in final_tasks():
        dataset, decoder, _, _ = TAG.match(tag).groups()
        folder = f"{HIERA_U}/test/{DECODERS[decoder]}/p1_99.5"
        session = f"{HIERA_U}/tuning/{DECODERS[decoder]}/p1_99.5"
        for name, (parameters, datasets) in SETS.items():
            if dataset not in datasets:
                continue
            new = command
            for old, replacement in (
                (f"--checkpoint {folder}/checkpoints/", f"--checkpoint {folder}_{name}/checkpoints/"),
                (f"--params {session}/dense/best_parameters.json",
                 f"--params {session}/{parameters}/best_parameters.json"),
            ):
                if new.count(old) != 1:
                    raise RuntimeError(f"{tag}: expected '{old}' once.")
                new = new.replace(old, replacement)
            new, count = re.subn("-e " + re.escape(folder) + "(?= |$)", f"-e {folder}_{name}", new)
            if count != 1 or re.search(re.escape(folder) + "( |/|$)", new):
                raise RuntimeError(f"{tag}: the final experiment folder is still in the command.")
            new_deps = "-" if deps == "-" else ",".join(new_tag(dep, name) for dep in deps.split(","))
            path = os.path.join(output, FILES[decoder[:6]].format(name=name))
            lists.setdefault(path, []).append((new_tag(tag, name), new_deps, new))
    for path, tasks in lists.items():
        tags = [task[0] for task in tasks]
        assert len(set(tags)) == len(tags)
        assert all(dep in tags for _, deps, _ in tasks if deps != "-" for dep in deps.split(","))
        with open(path, "w") as f:
            f.writelines("\t".join(task) + "\n" for task in tasks)
        print(f"{path}: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
