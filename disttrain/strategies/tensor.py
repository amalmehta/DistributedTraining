"""Tensor parallel (Megatron-LM, arXiv 1909.08053), and tensor + data parallel together. Written out by hand.

Every Block's matrices are cut across T ranks, so each rank does 1/T of every layer:

    qkv, mlp.0   cut by columns (output features): each rank makes its own heads and hidden units
    proj, mlp.2  cut by rows (input features): each rank makes a partial result, and the parts are summed

Two operators join the pieces. `enter` passes activations in unchanged, and sums their gradients across ranks on
the way back. `leave` sums the partial results, and passes gradients back unchanged. That is two all-reduces per
Block forward and two backward. Embeddings, layer norms, the head and the biases of the row-cut layers are copied
on every rank; each copy sees the same inputs and gradients, so the copies stay equal.

"tensor_ddp" lays the ranks out as a grid. Each row of the grid is one full copy of the model, cut across
`--tensor-ranks` ranks. Each copy trains on its own slice of the batch, and ranks holding the same piece average
their gradients.
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from ..config import Config
from ..dist_utils import gather_objects
from ..model import Block, build_model, lm_loss
from ..muon import Muon, joined
from .base import Strategy, tensor_bytes


def summed(x, group):
    # Always summed in fp32: bf16 sums would depend on how the work was split.
    x = x.detach().float().clone()
    dist.all_reduce(x, group=group)
    return x


class Enter(torch.autograd.Function):
    """Identity forward, all-reduce backward."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return summed(grad, ctx.group).to(grad.dtype), None


class Leave(torch.autograd.Function):
    """All-reduce forward, identity backward."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.dtype = x.dtype
        return summed(x, group)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.dtype), None


# How each Block parameter is cut: the dimension, or None for a full copy on every rank.
# qkv stacks the queries, keys and values, so each third is cut separately to keep heads whole.
CUT = {"qkv.weight": 0, "qkv.bias": 0, "mlp.0.weight": 0, "mlp.0.bias": 0, "proj.weight": 1, "mlp.2.weight": 1}


def cut_dim(name):
    """`name` is a TinyGPT name such as "layers.2.mlp.0.weight"."""
    return CUT.get(name.split(".", 2)[2]) if name.count(".") > 1 else None


def cut(name, full, rank, ranks):
    """This rank's piece of a full tensor."""
    dim = cut_dim(name)
    if dim is None or not full.dim():
        return full
    if ".qkv." in name:
        return torch.cat([third.chunk(ranks)[rank] for third in full.chunk(3)])
    return full.chunk(ranks, dim)[rank]


def join(name, pieces):
    """The full tensor from every rank's piece, in rank order."""
    dim = cut_dim(name)
    if dim is None or not pieces[0].dim():
        return pieces[0]
    if ".qkv." in name:
        return torch.cat([p.chunk(3)[i] for i in range(3) for p in pieces])
    return torch.cat(pieces, dim)


class CutBlock(nn.Module):
    """One rank's share of a Block. Same parameter names, smaller tensors."""

    def __init__(self, cfg: Config, group, ranks):
        super().__init__()
        d, self.group, self.n_heads = cfg.d_model, group, cfg.n_heads // ranks
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d // ranks)
        self.proj = nn.Linear(d // ranks, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d // ranks), nn.GELU(), nn.Linear(4 * d // ranks, d))

    def leave(self, layer, x):
        """A row-cut layer: sum the partial products first, then add the bias once."""
        return Leave.apply(F.linear(x, layer.weight), self.group) + layer.bias

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(Enter.apply(self.ln1(x), self.group)).chunk(3, dim=2)
        q, k, v = (t.view(B, T, self.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.leave(self.proj, y.transpose(1, 2).reshape(B, T, -1))
        h = self.mlp[1](self.mlp[0](Enter.apply(self.ln2(x), self.group)))
        return x + self.leave(self.mlp[2], h)


class TensorStrategy(Strategy):
    name = "tensor"

    def tensor_ranks(self):
        return self.ctx.world

    def setup(self):
        cfg, ctx = self.cfg, self.ctx
        T = self.T = self.tensor_ranks()
        if T < 1 or ctx.world % T:
            raise SystemExit(f"--tensor-ranks {T} doesn't divide the {ctx.world} processes")
        if cfg.n_heads % T:
            raise SystemExit(f"--n-heads must be divisible by the tensor ranks ({cfg.n_heads} heads, {T} ranks)")
        if cfg.precision == "fp16":
            # Every rank would need the same skip-step decision.
            raise SystemExit(f"{self.name} supports --precision fp32 or bf16")
        self.D = ctx.world // T
        self.copy, self.piece = divmod(ctx.rank, T)
        # Every rank creates every group, in the same order: torch.distributed requires it.
        rows = [dist.new_group([d * T + t for t in range(T)]) for d in range(self.D)]
        cols = [dist.new_group([d * T + t for d in range(self.D)]) for t in range(T)]
        self.tensor_group, self.data_group = rows[self.copy], cols[self.piece]

        full = build_model(cfg)   # the shared seed gives every rank the same weights; keep our pieces
        weights = dict(full.named_parameters())
        self.model = full
        for i, layer in enumerate(full.layers):
            if isinstance(layer, Block):
                full.layers[i] = CutBlock(cfg, self.tensor_group, T)
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.copy_(cut(name, weights[name], self.piece, T))
        self.model.to(ctx.device)
        self.optimizer = self.make_optimizer(self.model.parameters())

    def make_muon(self):
        return Muon(self.named_params(), self.cfg.lr, self.cfg.weight_decay,
                    joined(cut, join, self.tensor_group, self.piece, self.T))

    def train_step(self, tokens, targets):
        per = self.cfg.global_batch // self.D
        rows = slice(self.copy * per, (self.copy + 1) * per)
        tokens, targets = tokens[rows].to(self.ctx.device), targets[rows].to(self.ctx.device)
        self.optimizer.zero_grad(set_to_none=True)
        with self.autocast():
            loss = lm_loss(self.model(tokens), targets)
        self.backward(loss)
        report = loss.detach().clone()
        if self.D > 1:
            grads = [p.grad for p in self.model.parameters()]
            flat = _flatten_dense_tensors(grads)
            dist.all_reduce(flat, group=self.data_group)
            for g, new in zip(grads, _unflatten_dense_tensors(flat / self.D, grads)):
                g.copy_(new)
            dist.all_reduce(report, group=self.data_group)
        self.optimizer_step()
        return report.item() / self.D

    # --- checkpoints: cut on load, joined on save ------------------------------------------

    def load_full_state(self, params, optim):
        mine = lambda name, t: cut(name, t, self.piece, self.T)
        super().load_full_state({n: mine(n, p) for n, p in params.items()},
                                {n: {k: mine(n, v) for k, v in s.items()} for n, s in optim.items()})

    def full_state(self):
        pieces = gather_objects(self.local_state(), self.ctx)[:self.T]   # the first copy of the model
        params = {n: join(n, [p[n] for p, _ in pieces]) for n in pieces[0][0]}
        optim = {n: {k: join(n, [o[n][k] for _, o in pieces]) for k in s} for n, s in pieces[0][1].items()}
        return params, optim

    def comm_bytes_per_step(self, n_params):
        # Ring all-reduces: four activation-sized ones per Block, then this rank's gradients across copies.
        # Muon gathers the cut matrices once.
        ring = lambda w, size: 2 * (w - 1) / w * size
        act = self.cfg.global_batch // self.D * self.cfg.seq_len * self.cfg.d_model * 4
        return int(4 * self.cfg.n_layers * ring(self.T, act) + ring(self.D, tensor_bytes(self.model.parameters()))
                   + (self.T - 1) / self.T * self.matrix_bytes())


class TensorDDPStrategy(TensorStrategy):
    name = "tensor_ddp"

    def tensor_ranks(self):
        return self.cfg.tensor_ranks
