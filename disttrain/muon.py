"""Muon (Jordan et al., 2024, github.com/KellerJordan/Muon), written out by hand and split across processes.

AdamW scales each number in a matrix on its own. Muon treats the matrix as one thing: it keeps a running average of
the gradient, then replaces it with the nearest matrix whose directions all have about the same strength
(`orthogonalize`), so no direction in the weights is starved. The two scalings are Moonlight's (arXiv 2502.16982):
updates sized like AdamW's, so both can share a learning rate, and decoupled weight decay.

Only the matrices inside Blocks use Muon. Embeddings, the head, biases and layer norms stay on AdamW.

The hard part when training is split: AdamW can update any piece of a matrix alone, Muon can't. Its update depends
on the whole matrix. So every split needs a way to bring one together, `whole(jobs)` below:

    ddp            every rank has the whole update; ranks share out the matrices and pass the answers around
    fsdp           each rank has a slice of the flattened Block; gather the slices, update, keep your own slice
    pipeline       a stage already has its matrices whole; nothing to do
    tensor         each rank has a cut piece; gather the pieces, join, update, cut again
"""

import math

import torch
import torch.distributed as dist

MATRICES = ("qkv.weight", "proj.weight", "mlp.0.weight", "mlp.2.weight")
MOMENTUM = 0.95
BETAS, EPS = (0.9, 0.999), 1e-8          # AdamW's, for everything else


def is_matrix(name):
    """`name` may be a full TinyGPT name or one relative to its Block."""
    return name.endswith(MATRICES)


def newton_schulz(x, steps=5):
    """Push every singular value of x toward 1, keeping its directions. No SVD: only matrix products."""
    wide = x.shape[0] <= x.shape[1]
    x = x if wide else x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
    return x if wide else x.T


def orthogonalize(name, u):
    """The full matrix's update direction. qkv stacks three matrices, and each is its own."""
    parts = u.chunk(3) if name.endswith("qkv.weight") else (u,)
    return torch.cat([0.2 * math.sqrt(max(p.shape)) * newton_schulz(p) for p in parts])


class Muon(torch.optim.Optimizer):
    """Muon on the Block matrices and AdamW on the rest.

    `named` is a list of (name, parameter). `whole` takes [(name, u)], this rank's pieces, and returns their
    orthogonalized updates, cut the same way. State keeps AdamW's names: "exp_avg" is the running average of the
    gradient in both. Matrices have no "exp_avg_sq", so Muon holds about half of AdamW's state.
    """

    def __init__(self, named, lr, weight_decay, whole=None):
        named = list(named)
        self.whole = whole or (lambda jobs: [orthogonalize(n, u) for n, u in jobs])
        self.names = {p: n for n, p in named}
        super().__init__([p for _, p in named], dict(lr=lr, weight_decay=weight_decay))

    def matrix_mask(self, p):
        """True, False, or (FSDP) a mask over a flat parameter that holds both kinds."""
        return is_matrix(self.names[p])

    @torch.no_grad()
    def step(self):
        jobs = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s["step"] = torch.tensor(0.0)
                    s["exp_avg"] = torch.zeros_like(p)
                    if self.matrix_mask(p) is not True:
                        s["exp_avg_sq"] = torch.zeros_like(p)
                s["step"] += 1
                p.mul_(1 - group["lr"] * group["weight_decay"])
                self.update(p, s, group["lr"], jobs)
        if jobs:
            for (_, _, apply), new in zip(jobs, self.whole([(n, u) for n, u, _ in jobs])):
                apply(new)

    def update(self, p, s, lr, jobs):
        if self.matrix_mask(p):
            s["exp_avg"].lerp_(p.grad, 1 - MOMENTUM)
            look_ahead = torch.lerp(p.grad, s["exp_avg"], MOMENTUM)      # Nesterov
            jobs.append((self.names[p], look_ahead, lambda new, p=p, lr=lr: p.sub_(new, alpha=lr)))
        else:
            p.sub_(adam_direction(p.grad, s), alpha=lr)


def adam_direction(grad, s):
    s["exp_avg"].lerp_(grad, 1 - BETAS[0])
    s["exp_avg_sq"].mul_(BETAS[1]).addcmul_(grad, grad, value=1 - BETAS[1])
    t = s["step"].item()
    return s["exp_avg"] / (1 - BETAS[0] ** t) / ((s["exp_avg_sq"] / (1 - BETAS[1] ** t)).sqrt() + EPS)


class FlatMuon(Muon):
    """For FSDP, where a parameter is this rank's slice of a whole Block, flattened end to end.

    Matrices, biases and norms sit side by side in one slice, and a matrix can start on one rank and end on the
    next. So the momentum is updated slice by slice, the Block's momentum is gathered, each matrix is cut out of it
    and updated, and every rank keeps its own slice of the result.
    """

    def __init__(self, flat_params, lr, weight_decay, rank, world):
        self.rank, self.world = rank, world
        flat = list(flat_params)
        self.masks = {}
        for p in flat:
            full = torch.cat([torch.full((n,), is_matrix(name)) for name, n in zip(p._fqns, p._numels)])
            full = torch.nn.functional.pad(full, [0, p.numel() * world - full.numel()], value=False)
            self.masks[p] = full[rank * p.numel():(rank + 1) * p.numel()].to(p.device)
        super().__init__([(f"flat.{i}", p) for i, p in enumerate(flat)], lr, weight_decay)

    def matrix_mask(self, p):
        return self.masks[p]

    def update(self, p, s, lr, jobs):
        mask, g = self.masks[p], p.grad
        mean = s["exp_avg"]
        old = mean.clone()
        adam = adam_direction(g, s)                                   # right wherever mask is False
        s["exp_avg_sq"][mask] = 0
        mean.copy_(torch.where(mask, torch.lerp(old, g, 1 - MOMENTUM), mean))
        look_ahead = torch.lerp(g, mean, MOMENTUM)
        if any(is_matrix(n) for n in p._fqns):                        # the same answer on every rank
            pieces = [torch.empty_like(look_ahead) for _ in range(self.world)]
            dist.all_gather(pieces, look_ahead)
            block, start = torch.cat(pieces), 0
            for name, n, shape in zip(p._fqns, p._numels, p._shapes):
                if is_matrix(name):
                    block[start:start + n] = orthogonalize(name, block[start:start + n].view(shape)).reshape(-1)
                start += n
            mine = block[self.rank * p.numel():(self.rank + 1) * p.numel()]
            adam = torch.where(mask, mine, adam)
        p.sub_(adam, alpha=lr)


def shared_out(rank, world):
    """DDP: each rank orthogonalizes every world-th matrix, then passes its answers to the others."""
    def whole(jobs):
        out = [orthogonalize(n, u) if i % world == rank else torch.empty_like(u) for i, (n, u) in enumerate(jobs)]
        for i, new in enumerate(out):
            dist.broadcast(new, src=i % world)
        return out
    return whole


def joined(cut, join, group, rank, ranks):
    """Tensor parallel: gather a matrix's pieces, join them, orthogonalize the whole, keep this rank's piece."""
    def whole(jobs):
        out = []
        for name, u in jobs:
            pieces = [torch.empty_like(u) for _ in range(ranks)]
            dist.all_gather(pieces, u.contiguous(), group=group)
            out.append(cut(name, orthogonalize(name, join(name, pieces)), rank, ranks))
        return out
    return whole
