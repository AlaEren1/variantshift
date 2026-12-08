"""The lean preset must layer correctly over the base + GPU presets and select the intended experiments."""
from pathlib import Path

from variantshift.baselines import SMALL_GBM_GRID
from variantshift.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


def _cfg(*names):
    return load_config(*[ROOT / "configs" / f"{n}.yaml" for n in names])


def test_lean_layers_over_base_and_t4():
    c = _cfg("base", "t4_16gb", "lean")
    assert c["n_folds"] == 3 and c["seeds"] == [0, 1, 2] and c["train"]["epochs"] == 1
    assert c["experiments"] == ["lora_bce", "lora_rank", "abl_genebce", "abl_nollr"]
    assert c["baselines"]["zero_shot_use"] == ["esm2_150M"]       # list REPLACES base's three sizes
    assert c["baselines"]["gbm_small"] is True
    assert c["train"]["batch_windows"] == 2 and c["baselines"]["zero_shot_batch"] == 8   # T4 batch sizes survive
    assert c["model"]["backbone"].endswith("esm2_t30_150M_UR50D")    # same backbone as the zero-shot baseline


def test_full_plan_unchanged_without_lean():
    c = _cfg("base", "a100_40gb")
    assert c["n_folds"] == 5 and c["train"]["epochs"] == 3 and c["experiments"] is None
    assert c["baselines"]["zero_shot_use"] == ["esm2_35M", "esm2_150M", "esm2_650M"]


def test_every_lean_experiment_has_a_config_and_ablations_use_one_seed():
    c = _cfg("base", "lean")
    for name in c["experiments"]:
        e = load_config(ROOT / "configs" / "exp" / f"{name}.yaml")
        assert e["exp"] == name
        assert (e.get("seeds_override") == [0]) == name.startswith("abl_")


def test_small_gbm_grid_is_small_and_valid():
    assert len(SMALL_GBM_GRID) == 4
    assert all({"learning_rate", "max_leaf_nodes", "l2_regularization", "max_iter"} == set(g) for g in SMALL_GBM_GRID)
