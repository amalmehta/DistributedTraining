"""The core claim: every strategy trains the exact same model as one process would.

Distributed runs go through real `torchrun` subprocesses, just as a user would launch them.
"""

import json
import math
import subprocess
import sys

import pytest
import torch

from disttrain.config import Config
from disttrain.data import MarkovData
from disttrain.dist_utils import Context
from disttrain.model import build_model
from disttrain.muon import Muon, is_matrix, newton_schulz, orthogonalize
from disttrain.strategies.pipeline import stage_bounds
from disttrain.strategies.tensor import TensorDDPStrategy, TensorStrategy, cut, cut_dim, join
from disttrain.train import train

SMALL = ["--d-model", "32", "--n-heads", "2", "--n-layers", "4", "--seq-len", "16",
         "--global-batch", "8", "--microbatches", "4", "--steps", "6", "--log-every", "100"]


def small_config(**kw):
    base = dict(d_model=32, n_heads=2, n_layers=4, seq_len=16, global_batch=8,
                microbatches=4, steps=6, log_every=100)
    return Config(**{**base, **kw})


def run_torchrun(strategy, world, out, *extra):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--local-addr", "127.0.0.1", f"--nproc-per-node={world}",
           "-m", "disttrain.train", "--strategy", strategy, "--out", str(out), *SMALL, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads((out / "metrics.json").read_text())


@pytest.fixture(scope="module")
def baseline():
    return train(small_config(strategy="single"))


def test_batches_are_deterministic():
    d = MarkovData(16, 8, data_seed=7)
    a, b = d.global_batch(3, 4), d.global_batch(3, 4)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    assert (a[0][:, 1:] == a[1][:, :-1]).all()          # targets are inputs shifted by one
    assert not (d.global_batch(4, 4)[0] == a[0]).all()


def test_entropy_floor_is_below_uniform():
    d = MarkovData(64, 8, data_seed=1234)
    assert 0 < d.entropy_floor() < d.uniform_loss == pytest.approx(math.log(64))


@pytest.mark.parametrize("n_blocks,world", [(4, 1), (4, 2), (4, 4), (5, 2), (7, 3)])
def test_stage_bounds_cover_every_layer_once(n_blocks, world):
    bounds = stage_bounds(n_blocks, world)
    assert bounds[0][0] == 0 and bounds[-1][1] == n_blocks + 2
    assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:]))
    blocks = [min(hi, n_blocks + 1) - max(lo, 1) for lo, hi in bounds]
    assert max(blocks) - min(blocks) <= 1


def test_stage_bounds_rejects_too_many_stages():
    with pytest.raises(ValueError):
        stage_bounds(2, 3)


def test_single_process_learns(baseline):
    assert baseline["losses"][-1] < baseline["losses"][0]


@pytest.mark.parametrize("strategy,world", [("ddp", 2), ("fsdp", 2), ("pipeline", 2), ("pipeline", 4),
                                            ("tensor", 2), ("tensor_ddp", 4)])
def test_strategy_matches_single_process(strategy, world, baseline, tmp_path):
    result = run_torchrun(strategy, world, tmp_path)
    assert result["world"] == world
    for got, want in zip(result["losses"], baseline["losses"]):
        assert got == pytest.approx(want, abs=1e-4)


def test_fsdp_shards_memory(tmp_path):
    result = run_torchrun("fsdp", 2, tmp_path)
    full_bytes = result["n_params"] * 4
    for r in result["per_rank"]:
        assert r["memory"]["params"] <= full_bytes / 2 + 1024   # half, plus padding


# ---------------------------------------------------------------- tensor parallel

@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_cut_then_join_gives_back_every_parameter(ranks):
    for name, p in build_model(small_config(n_heads=4)).named_parameters():
        pieces = [cut(name, p, r, ranks) for r in range(ranks)]
        assert torch.equal(join(name, pieces), p)
        assert pieces[0].numel() * (1 if cut_dim(name) is None else ranks) == p.numel()


def test_qkv_cut_keeps_heads_whole():
    # Row i of a 2-head, width-8 qkv weight, labeled (query/key/value, head).
    rows = torch.tensor([[kind, head] for kind in range(3) for head in range(2) for _ in range(4)])
    for rank in range(2):
        piece = cut("layers.1.qkv.weight", rows, rank, 2)
        assert (piece[:, 1] == rank).all()                       # only this rank's head
        assert piece[:, 0].tolist() == [0] * 4 + [1] * 4 + [2] * 4   # its query, key and value, in order


def test_tensor_on_four_ranks_matches_single_and_cuts_memory(tmp_path):
    want = train(small_config(strategy="single", n_heads=4))
    got = run_torchrun("tensor", 4, tmp_path, "--n-heads", "4")
    for a, b in zip(got["losses"], want["losses"]):
        assert a == pytest.approx(b, abs=1e-4)
    params = dict(build_model(small_config(n_heads=4)).named_parameters())
    held = sum(p.numel() // (1 if cut_dim(n) is None else 4) for n, p in params.items()) * 4
    assert [r["memory"]["params"] for r in got["per_rank"]] == [held] * 4


def test_tensor_rejects_what_it_cannot_split():
    four = Context(0, 4, 0, torch.device("cpu"))
    with pytest.raises(SystemExit, match="n-heads must be divisible"):
        TensorStrategy(small_config(strategy="tensor"), four).setup()          # 2 heads, 4 ranks
    with pytest.raises(SystemExit, match="doesn't divide"):
        TensorDDPStrategy(small_config(strategy="tensor_ddp", tensor_ranks=3), four).setup()


# ---------------------------------------------------------------- checkpoints

def test_resume_continues_exactly(baseline, tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train(small_config(strategy="single", steps=3, save=ckpt))
    resumed = train(small_config(strategy="single", resume=ckpt))
    assert resumed["start_step"] == 3
    assert resumed["losses"] == baseline["losses"][3:]          # bit-for-bit


@pytest.mark.parametrize("saver,saver_world,resumer,resumer_world", [
    ("ddp", 2, "fsdp", 2),
    ("fsdp", 2, "pipeline", 2),
    ("pipeline", 2, "single", 1),
    ("fsdp", 2, "tensor", 2),
    ("tensor", 2, "single", 1),
    ("tensor_ddp", 4, "ddp", 2),
])
def test_resume_under_a_different_strategy(saver, saver_world, resumer, resumer_world, baseline, tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    run_torchrun(saver, saver_world, tmp_path / "a", "--steps", "3", "--save", ckpt)
    if resumer_world == 1:
        resumed = train(small_config(strategy=resumer, resume=ckpt))
    else:
        resumed = run_torchrun(resumer, resumer_world, tmp_path / "b", "--resume", ckpt)
    assert resumed["start_step"] == 3
    assert resumed["resumed_from"] == {"strategy": saver, "world": saver_world}
    for got, want in zip(resumed["losses"], baseline["losses"][3:]):
        assert got == pytest.approx(want, abs=1e-4)


def test_resume_rejects_a_different_model_shape(tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train(small_config(strategy="single", steps=2, save=ckpt))
    with pytest.raises(SystemExit, match="d_model"):
        train(Config(strategy="single", d_model=64, n_heads=2, n_layers=4, seq_len=16,
                     global_batch=8, steps=4, resume=ckpt))


def test_resume_needs_steps_left(tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train(small_config(strategy="single", steps=2, save=ckpt))
    with pytest.raises(SystemExit, match="already at step 2"):
        train(small_config(strategy="single", steps=2, resume=ckpt))


# ---------------------------------------------------------------- mixed precision

@pytest.fixture(scope="module")
def bf16_baseline():
    return train(small_config(strategy="single", precision="bf16"))


def test_bf16_tracks_fp32(bf16_baseline, baseline):
    assert bf16_baseline["losses"] != baseline["losses"]          # it really ran in bf16
    for got, want in zip(bf16_baseline["losses"], baseline["losses"]):
        assert got == pytest.approx(want, abs=0.05)


def test_bf16_keeps_fp32_weights_and_optimizer_state(bf16_baseline):
    mem = bf16_baseline["per_rank"][0]["memory"]
    assert mem["params"] == bf16_baseline["n_params"] * 4
    assert mem["optimizer"] == bf16_baseline["n_params"] * 8      # exp_avg + exp_avg_sq, fp32


@pytest.mark.parametrize("strategy", ["ddp", "fsdp", "pipeline", "tensor"])
def test_bf16_strategy_tracks_bf16_single(strategy, bf16_baseline, tmp_path):
    # Not bit-exact: bf16 rounding depends on how the batch and gradients are split.
    result = run_torchrun(strategy, 2, tmp_path, "--precision", "bf16")
    for got, want in zip(result["losses"], bf16_baseline["losses"]):
        assert got == pytest.approx(want, abs=0.02)


@pytest.mark.skipif(torch.cuda.is_available(), reason="only meaningful without a GPU")
def test_fp16_needs_a_gpu():
    with pytest.raises(SystemExit, match="needs a GPU"):
        train(small_config(strategy="single", precision="fp16"))


# ---------------------------------------------------------------- Muon

@pytest.fixture(scope="module")
def muon_baseline():
    return train(small_config(strategy="single", optimizer="muon"))


@pytest.mark.parametrize("shape", [(32, 32), (128, 32), (32, 128)])
def test_newton_schulz_evens_out_every_direction(shape):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    fade = torch.logspace(0, -1.5, min(shape))                    # some directions 30 times stronger than others
    x = x * (fade if shape[0] >= shape[1] else fade[:, None])
    u, before, vh = torch.linalg.svd(x, full_matrices=False)
    y = newton_schulz(x)
    after = torch.linalg.svdvals(y)
    assert before.max() / before.min() > 10
    assert after.max() < 1.3 and after.max() / after.min() < 3.5
    # Same directions: in x's own basis the result is still diagonal.
    core = u.T @ y @ vh.T
    assert (core - torch.diag(core.diag())).abs().max() < 1e-4


def test_qkv_is_three_matrices():
    u = torch.randn(96, 32, generator=torch.Generator().manual_seed(1))
    whole = orthogonalize("layers.1.qkv.weight", u)
    for i in range(3):
        alone = orthogonalize("layers.1.proj.weight", u[32 * i:32 * (i + 1)])
        assert torch.allclose(whole[32 * i:32 * (i + 1)], alone)


def test_muon_leaves_everything_else_to_adamw():
    def steps(make):
        model = build_model(small_config())
        opt = make(model)
        for i in range(3):
            torch.manual_seed(i)
            for p in model.parameters():
                p.grad = torch.randn_like(p)
            opt.step()
        return dict(model.named_parameters())
    adamw = steps(lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01))
    muon = steps(lambda m: Muon(m.named_parameters(), 3e-3, 0.01))
    for name, p in muon.items():
        assert torch.allclose(p, adamw[name], atol=1e-6) != is_matrix(name), name


def test_muon_learns_with_less_state(muon_baseline, baseline):
    assert muon_baseline["losses"][-1] < muon_baseline["losses"][0]
    assert muon_baseline["losses"] != baseline["losses"]
    state = lambda r: r["per_rank"][0]["memory"]["optimizer"]
    assert state(muon_baseline) < 0.65 * state(baseline)


@pytest.mark.parametrize("strategy,world", [("ddp", 2), ("fsdp", 2), ("fsdp", 3), ("pipeline", 2),
                                            ("tensor", 2), ("tensor_ddp", 4)])
def test_muon_strategy_matches_single_process(strategy, world, muon_baseline, tmp_path):
    batch = ["--global-batch", "9"] if world == 3 else []          # 3 ranks: matrices straddle the slices
    want = train(small_config(strategy="single", optimizer="muon", global_batch=9)) if world == 3 else muon_baseline
    result = run_torchrun(strategy, world, tmp_path, "--optimizer", "muon", *batch)
    for got, expected in zip(result["losses"], want["losses"]):
        assert got == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("saver,resumer", [("fsdp", "tensor"), ("tensor", "fsdp"), ("ddp", "pipeline")])
def test_muon_resumes_under_a_different_strategy(saver, resumer, muon_baseline, tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    run_torchrun(saver, 2, tmp_path / "a", "--optimizer", "muon", "--steps", "3", "--save", ckpt)
    saved = torch.load(ckpt)["optim"]
    assert all(("exp_avg_sq" in s) != is_matrix(n) for n, s in saved.items())
    resumed = run_torchrun(resumer, 2, tmp_path / "b", "--optimizer", "muon", "--resume", ckpt)
    for got, want in zip(resumed["losses"], muon_baseline["losses"][3:]):
        assert got == pytest.approx(want, abs=1e-4)


def test_resume_rejects_a_different_optimizer(tmp_path):
    ckpt = str(tmp_path / "ckpt.pt")
    train(small_config(strategy="single", steps=2, save=ckpt))
    with pytest.raises(SystemExit, match="saved with --optimizer adamw"):
        train(small_config(strategy="single", optimizer="muon", resume=ckpt))
