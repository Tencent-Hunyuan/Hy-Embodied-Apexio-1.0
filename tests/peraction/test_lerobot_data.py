"""Post-training data path on a synthetic G2 dataset: stats preparation, the reader for G2 and for a head-only body,
the sample contract, and what an embodiment refuses."""

import os

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("av")

from omegaconf import OmegaConf
from synthetic_eef import ACTION_DIM, STATE_DIM, make_dataset

from apexio_peraction.cli import main as peraction
from apexio_peraction.data.embodiment import CONFIG_DIR, load_embodiment
from apexio_peraction.data.lerobot import LeRobotDataset, build_stats
from apexio_peraction.data.transforms.normalize import load_stats, save_stats

G2_SPEC = OmegaConf.to_container(OmegaConf.load(CONFIG_DIR / "agibot_g2_eef.yaml"))
HEAD_ONLY = {
    **G2_SPEC,
    "name": "g2_head_only",
    "cameras": {"head": {"video": "observation.images.head", "pretrain": "head"}},
}


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory):
    return make_dataset(tmp_path_factory.mktemp("g2") / "data")


def test_packaged_embodiments_are_named_by_their_file():
    paths = sorted(CONFIG_DIR.glob("*.yaml"))
    assert paths
    for path in paths:
        assert load_embodiment(path.stem).name == path.stem


def test_data_stats_and_read_samples(dataset_root, tmp_path):
    stats = tmp_path / "stats.safetensors"
    assert (
        peraction(
            [
                "data",
                "stats",
                "--embodiment",
                "agibot_g2_eef",
                "--data-root",
                str(dataset_root),
                "--stats-out",
                str(stats),
            ]
        )
        == 0
    )
    pickled = tmp_path / "stats.npy"
    np.save(pickled, {"agibot_g2_eef": {"mean": np.zeros(32)}}, allow_pickle=True)
    with pytest.raises(ValueError, match="safetensors"):  # a pickle is never loaded
        load_stats(str(pickled))
    ds = LeRobotDataset.from_config(
        {
            "data_root": str(dataset_root),
            "val_every": 0,
            "normalization_stats_path": str(stats),
            "image_height": 24,
            "image_width": 32,
            "state_aug": {"root_pos": 0.1},
        },
        "agibot_g2_eef",
    )
    assert len(ds) == 40 + 36
    s = ds[5]
    assert tuple(s["images"].shape) == (3, 2, 3, 24, 32)  # cameras x frames (steps 0, 15) x CHW
    assert tuple(s["cognition_sys1_images"].shape) == (3, 3, 24, 32)
    assert tuple(s["action"].shape) == (15, ACTION_DIM) and tuple(s["state_future"].shape) == (15, STATE_DIM)
    assert s["instruction"] and np.isfinite(s["action"].numpy()).all()
    assert not s["state_future"][:, 30:39].any()  # the masked head pose
    # the stats name the chunks they were cut from; a reader that cuts others refuses them
    cfg = {"data_root": str(dataset_root), "val_every": 0, "normalization_stats_path": str(stats), "num_frames": 11}
    with pytest.raises(ValueError, match="rerun apexio-peraction data stats"):
        LeRobotDataset.from_config({**cfg, "image_height": 24, "image_width": 32}, "agibot_g2_eef")


def test_a_head_only_body_reads_one_camera(dataset_root, tmp_path):
    emb = load_embodiment(HEAD_ONLY)
    stats = tmp_path / "stats.safetensors"
    save_stats(str(stats), build_stats(str(dataset_root), emb))
    s = LeRobotDataset(
        emb, str(dataset_root), val_every=0, normalization_stats_path=str(stats), image_height=24, image_width=32
    )[3]
    assert tuple(s["images"].shape) == (1, 2, 3, 24, 32) and s["camera_names"] == ["head"]
    assert tuple(s["cognition_sys1_images"].shape) == (1, 3, 24, 32)
    umask = os.umask(0o022)
    try:
        save_stats(str(tmp_path / "shared.safetensors"), build_stats(str(dataset_root), emb))
    finally:
        os.umask(umask)
    assert (tmp_path / "shared.safetensors").stat().st_mode & 0o777 == 0o644  # safetensors alone writes 0600


def test_unknown_data_keys_and_bad_embodiments_are_refused(dataset_root):
    with pytest.raises(KeyError, match="pretrain_aligned"):
        LeRobotDataset.from_config({"data_root": str(dataset_root), "pretrain_aligned": True}, "agibot_g2_eef")
    for change, match in (
        ({"cameras": {}}, "camera"),
        ({"relative": ["l_aperture"]}, "relative"),
        ({"grippers": ["torso_pose_root"]}, "grippers"),
        ({"masked_state": ["nope"]}, "masked_state"),
        ({"state": [["a", 3, "eef_pose"]]}, "eef_pose"),
        ({"extra": 1}, "unknown keys"),
    ):
        with pytest.raises(ValueError, match=match):
            load_embodiment({**G2_SPEC, **change})
    with pytest.raises(ValueError, match="no video"):
        LeRobotDataset(
            load_embodiment({**HEAD_ONLY, "cameras": {"top": {"video": "observation.images.top"}}}),
            str(dataset_root),
            val_every=0,
        )
