"""Single-row decode graph. Page policy and calibration execute outside capture."""
import torch
from .runtime import graph_length


class GraphDecodeRunner:
    def __init__(self, model, cache, active_ctx):
        self.model, self.cache, self.active_ctx = model, cache, active_ctx
        self.pointers = [(x.keys.data_ptr(), x.values.data_ptr()) for x in cache.layers]
        dev = cache.layers[0].keys.device
        self.ids = torch.empty((1, 1), device=dev, dtype=torch.long)
        self.pos = torch.empty((1, 1), device=dev, dtype=torch.long)
        self.cache_pos = torch.empty((1,), device=dev, dtype=torch.long)
        self.length = torch.empty((), device=dev, dtype=torch.int32)
        self.graph = None

    def matches(self, cache):
        return self.cache is cache and self.pointers == [(x.keys.data_ptr(), x.values.data_ptr()) for x in cache.layers]

    def _forward(self):
        return self.model(input_ids=self.ids, position_ids=self.pos,
                          cache_position=self.cache_pos, past_key_values=self.cache,
                          use_cache=True, logits_to_keep=1).logits[:, -1, :]

    def __call__(self, ids, positions, cache_position):
        self.ids.copy_(ids)
        self.pos.copy_(positions.view(1, 1))
        self.cache_pos.fill_(cache_position)
        self.length.fill_(cache_position + 1)
        if self.graph is None:
            token = graph_length.set(self.length)
            self.active_ctx['graph_capture'] = True
            for layer in self.cache.layers:
                layer.graph_mode = True
            try:
                # Compile/warm kernels off the default stream before capture.
                stream = torch.cuda.Stream(device=self.ids.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self._forward()
                torch.cuda.current_stream().wait_stream(stream)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.logits = self._forward()
            finally:
                graph_length.reset(token)
                self.active_ctx['graph_capture'] = False
                for layer in self.cache.layers:
                    layer.graph_mode = False
        self.graph.replay()
        for layer in self.cache.layers:
            layer.cur_len = cache_position + 1
        return self.logits
