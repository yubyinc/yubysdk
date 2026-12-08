"""coremltools lowering: GroupNorm(1, C) and demucsfast::axisnorm -> single MIL layer_norm (+ per-channel mul/add),
the same normalization lowering the shipped htdemucs.mlpackage uses."""
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.frontend.torch.torch_op_registry import register_torch_op
from coremltools.converters.mil.frontend.torch import ops as T

def _affine(x, w, b, name):
    rank = x.rank
    if w is not None:
        x = mb.mul(x=x, y=np.reshape(w.val, (1, -1) + (1,) * (rank - 2)), name=name + '_w' if b is not None else name)
    if b is not None:
        x = mb.add(x=x, y=np.reshape(b.val, (1, -1) + (1,) * (rank - 2)), name=name)
    return x

@register_torch_op(override=True)
def group_norm(context, node):
    x, G, w, b, eps = T._get_inputs(context, node, expected=6)[:5]
    if G.val != 1:
        raise NotImplementedError('group_norm with groups > 1')
    y = mb.layer_norm(x=x, axes=list(range(1, x.rank)), epsilon=float(eps.val), name=node.name + '_ln')
    context.add(_affine(y, w, b, node.name), node.name)

@register_torch_op(torch_alias=["demucsfast::axisnorm"])
def axisnorm(context, node):
    x, axes, eps = T._get_inputs(context, node, expected=3)
    context.add(mb.layer_norm(x=x, axes=[int(a) for a in axes.val], epsilon=float(eps.val), name=node.name), node.name)
