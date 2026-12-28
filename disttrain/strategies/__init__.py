from .ddp import DDPStrategy
from .fsdp import FSDPStrategy
from .pipeline import PipelineStrategy
from .single import SingleStrategy
from .tensor import TensorDDPStrategy, TensorStrategy

STRATEGY_CLASSES = {
    "single": SingleStrategy,
    "ddp": DDPStrategy,
    "fsdp": FSDPStrategy,
    "pipeline": PipelineStrategy,
    "tensor": TensorStrategy,
    "tensor_ddp": TensorDDPStrategy,
}


def get_strategy(cfg, ctx):
    return STRATEGY_CLASSES[cfg.strategy](cfg, ctx)
