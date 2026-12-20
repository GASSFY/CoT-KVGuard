"""Request-local optional acceleration; reference behavior is the default."""
from contextlib import contextmanager
from contextvars import ContextVar

_backend = ContextVar('kvguard_backend', default='torch')


def enabled():
    return _backend.get() in ('triton', 'triton_split', 'triton_graph')


def split_attention_enabled():
    return _backend.get() == 'triton_split'


@contextmanager
def kernel_backend(name):
    if name not in ('torch', 'triton', 'triton_split', 'triton_graph'):
        raise ValueError(f'Unknown kernel backend: {name}')
    token = _backend.set(name)
    try:
        yield
    finally:
        _backend.reset(token)


def graph_enabled():
    return _backend.get() == 'triton_graph'


# Set only while capturing. The graph retains the length tensor on the device.
graph_length = ContextVar('kvguard_graph_length', default=None)
