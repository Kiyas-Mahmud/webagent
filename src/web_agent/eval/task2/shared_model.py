"""One Qwen2.5-VL-7B in GPU memory for both the actor and the trained assessor (16 GB GPUs).

The DGX runs load two copies of the same frozen 4-bit base: a plain one for the
actor and one with the trained LoRA and heads for the assessor. Two copies do not
fit in 16 GB, so here there is one copy:

  assessor call   LoRA on, the unchanged Qwen25Assessor code and float32 maths;
  actor call      LoRA off, i.e. the frozen base, inside bfloat16 autocast.

Autocast is needed because the k-bit loader keeps hidden states in float32, and
PyTorch then builds a full tokens x tokens attention matrix: about 7 GB at 8,000
tokens, while real Browser Use prompts reach 15,000. It changes the actor's
arithmetic slightly, so an occasional token can differ from the DGX runs. Every
configuration that is compared must therefore use the same backend; the backend
is part of the frozen plan.

The input embedding and output layer are stored in bfloat16, the precision they
have in the released weights; the loader had only widened them. The embedding
output is widened again, and autocast runs the output layer in bfloat16 anyway,
so both changes save memory (about 2 GB) without changing a result.

Prompts above LONG_PROMPT tokens run the feed-forward layers in blocks of tokens.
These layers treat every token separately, so this is the same computation with a
lower peak; shorter prompts take the ordinary path.
"""
from contextlib import contextmanager

LONG_PROMPT = 16384
BLOCK = 4096


def run_long_feed_forward_in_blocks(layers):
    """Split only sequences longer than LONG_PROMPT; everything else calls the layer unchanged."""
    import torch

    def in_blocks(forward):
        def run(hidden):
            if hidden.shape[1] <= LONG_PROMPT:
                return forward(hidden)
            return torch.cat([forward(part) for part in hidden.split(BLOCK, dim=1)], dim=1)
        return run
    for layer in layers:
        layer.mlp.forward = in_blocks(layer.mlp.forward)


def store_token_tables_in_bf16(model):
    """Undo the loader's float32 widening of the token embedding and lm_head, keeping their results."""
    import torch
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    for name, module in (('embedding', embedding), ('lm_head', head)):
        wide = module.weight.data
        narrow = wide.to(torch.bfloat16)
        if not torch.equal(narrow.to(wide.dtype), wide):
            raise ValueError(f'{name} is not stored exactly by bfloat16')
        module.weight.data = narrow
    embedding.register_forward_hook(lambda module, args, output: output.to(torch.float32))
    head.register_forward_pre_hook(lambda module, args: (args[0].to(module.weight.dtype), *args[1:]))
    torch.cuda.empty_cache()


class SharedQwen25Actor:
    """The frozen base seen through the assessor's model with its LoRA switched off."""

    def __init__(self, backend, paths):
        from peft.tuners.lora.layer import LoraLayer
        from web_agent.eval.task1.qwen25_backends import qwen25_generation_config
        self.model = backend.model.encoder.model
        self.processor = backend.processor
        self.generation_config = qwen25_generation_config(paths)
        self.layers = [m for m in self.model.modules() if isinstance(m, LoraLayer)]
        if not self.layers:
            raise ValueError('The shared model has no LoRA layers')
        self.assert_adapter_state()

    def assert_adapter_state(self):
        """Between calls the assessor's LoRA is active and everything is frozen."""
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError('Inference model must remain frozen/eval')
        if any(l.disable_adapters or l.merged or list(l.active_adapters) != ['default'] for l in self.layers):
            raise ValueError('The assessor LoRA is not active between actor calls')

    @contextmanager
    def generation_context(self):
        import torch
        try:
            with self.model.disable_adapter(), torch.autocast('cuda', dtype=torch.bfloat16):
                if not all(l.disable_adapters for l in self.layers):
                    raise ValueError('The actor must run without the trained LoRA')
                yield
        finally:
            # PEFT marks the adapter trainable when it switches it back on.
            self.model.requires_grad_(False)


def load_shared(paths):
    """(actor, assessor) on one set of weights."""
    from web_agent.eval.task2.assessment import Qwen25TransitionAssessor
    assessor = Qwen25TransitionAssessor.load(paths)
    store_token_tables_in_bf16(assessor.backend.model.encoder.model)
    language = next(m for name, m in assessor.backend.model.encoder.model.named_modules() if name.endswith('language_model'))
    run_long_feed_forward_in_blocks(language.layers)
    actor = SharedQwen25Actor(assessor.backend, paths)
    actor.generation_config.max_new_tokens = 512
    return actor, assessor
