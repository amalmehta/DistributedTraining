"""Run configuration: one dataclass, filled from the command line."""

import argparse
from dataclasses import dataclass, asdict, fields

STRATEGIES = ("single", "ddp", "fsdp", "pipeline", "tensor", "tensor_ddp")
PRECISIONS = ("fp32", "bf16", "fp16")
OPTIMIZERS = ("adamw", "muon")


@dataclass
class Config:
    strategy: str = "single"
    # model
    vocab_size: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    seq_len: int = 64
    # training
    global_batch: int = 32       # sequences per optimizer step, summed over all ranks
    microbatches: int = 4        # pipeline only: how many pieces each batch is cut into
    tensor_ranks: int = 2        # tensor_ddp only: how many ranks share one copy of the model
    steps: int = 150
    precision: str = "fp32"      # fp32, or bf16/fp16 mixed precision (weights stay fp32)
    optimizer: str = "adamw"     # muon: the Block matrices use Muon, the rest AdamW
    lr: float = 3e-3
    weight_decay: float = 0.01
    seed: int = 0                # model init
    data_seed: int = 1234        # the Markov chain and the batches drawn from it
    log_every: int = 10
    out: str = ""                # folder for metrics.json; empty = don't write
    # checkpoints
    save: str = ""               # checkpoint file to write; empty = don't save
    save_every: int = 0          # also save every N steps (0 = only at the end)
    resume: str = ""             # checkpoint file to continue from

    def to_dict(self):
        return asdict(self)


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(
        description="Train the same small transformer with any distributed strategy.")
    for f in fields(Config):
        kw = {"default": f.default, "type": type(f.default)}
        if f.name == "strategy":
            kw["choices"] = STRATEGIES
        if f.name == "precision":
            kw["choices"] = PRECISIONS
        if f.name == "optimizer":
            kw["choices"] = OPTIMIZERS
        p.add_argument("--" + f.name.replace("_", "-"), dest=f.name, **kw)
    return Config(**vars(p.parse_args(argv)))
