"""The new layouts are really new, always solvable, and scored right. No trained model runs here."""
import numpy as np
import pytest

import shift
from posttrain.env import DOOR, GOAL, KEY, WALL, BatchEnv, _bfs, expert_path, make_level
from posttrain.layouts import LAYOUTS, looks_like_training, make_layouts


@pytest.mark.parametrize("kind", LAYOUTS)
def test_solvable_new_and_different(kind):
    lv = make_layouts(300, 1, kind)
    assert len({(g.tobytes(), a) for g, a in lv}) == 300
    for g, a in lv:
        assert not looks_like_training(g)
        assert (g == DOOR).sum() == (2 if kind == "two_doors" else 1)
        assert (g == KEY).sum() == (g == GOAL).sum() == 1
        env = BatchEnv([g], [a])
        for act in expert_path(g, a):
            env.step([act])
        assert env.success[0]


@pytest.mark.parametrize("kind", LAYOUTS)
def test_the_door_is_needed(kind):
    """The goal can't be reached without the key, so each layout really divides the grid."""
    for g, a in make_layouts(200, 2, kind):
        assert _bfs(g, tuple(a), tuple(np.argwhere(g == GOAL)[0]), door_open=False) is None


def test_every_training_maze_is_recognised():
    rng = np.random.default_rng(3)
    assert all(looks_like_training(make_level(rng, d)[0]) for d in ("train", "hard") for _ in range(300))


def test_loose_walls_are_as_dense_as_in_training():
    """Crooked and straight walls take up the same cells, so total walls should match."""
    rng = np.random.default_rng(4)
    train = np.mean([(make_level(rng)[0][1:-1, 1:-1] == WALL).sum() for _ in range(600)])
    new = np.mean([(g[1:-1, 1:-1] == WALL).sum() for g, _ in make_layouts(600, 4, "crooked")])
    assert abs(train - new) < 0.4


def scores(sft, grpo, dpo, old=(0.7, 0.8)):
    wob = np.linspace(-0.01, 0.01, 8)
    new = lambda v: {k: list(v + wob) for k in LAYOUTS}
    return {"sft": {**new(sft), "training kind": [old[0]] * 8}, "grpo": {**new(grpo), "training kind": [old[1]] * 8},
            "dpo": {**new(dpo - 2 * wob), "training kind": [0.8] * 8}}


def test_verdicts():
    j = shift.judge(scores(0.5, 0.56, 0.5))
    assert [j[k]["verdict"] for k in ("S1", "S2", "S3")] == ["supported"] * 3
    assert j["S1"]["points"] == pytest.approx(6)
    j = shift.judge(scores(0.5, 0.51, 0.51, old=(0.7, 0.705)))
    assert [j[k]["verdict"] for k in ("S1", "S2", "S3")] == ["refuted", "refuted", "can't tell"]
    assert shift.judge(scores(0.5, 0.53, 0.6))["S1"]["verdict"] == "can't tell"
