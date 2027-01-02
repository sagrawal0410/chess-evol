"""Build (bank, actor) for the configured backbone, plus a tiny offline test model."""
from __future__ import annotations

import torch

from .adapter_bank import AdapterBank
from .base import DISCUSS, EVALUATE, PROPOSAL, VOTE, RandomPolicy
from .prompt_builder import _MOVEMENT, system_text
from .qwen_actor import LMActor

_CHAT = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class Float32Head(torch.nn.Module):
    """Frozen output projection evaluated in float32.

    bf16 stores logits near 20-30 in steps of 0.125, which hides small policy changes
    and adds noise to every PPO ratio. Costs one float32 copy of the head weights.
    """

    def __init__(self, head: torch.nn.Linear):
        super().__init__()
        if head.bias is not None:
            raise ValueError("expected an output head without bias")
        self.register_buffer("weight32", head.weight.detach().float(), persistent=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(hidden.float(), self.weight32)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def tiny_tokenizer():
    """Small byte-level BPE trained in-process on the static prompt text (deterministic)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [system_text(p, c) for p in _MOVEMENT for c in (True, False)]
    corpus.append("Private memory: Turn 1: you stood on e2; you proposed e2e4; you voted N_g g1f3")
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=700,
            initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
            special_tokens=["<|im_start|>", "<|im_end|>"],
            show_progress=False,
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>")
    fast.chat_template = _CHAT
    return fast


def load_backbone(cfg, seed: int):
    """Returns (base_model, tokenizer, info)."""
    if cfg.backend == "tiny":
        from transformers import Qwen3Config, Qwen3ForCausalLM

        tokenizer = tiny_tokenizer()
        torch.set_num_threads(min(2, torch.get_num_threads()))  # faster for tiny matrices
        torch.manual_seed(seed)
        base = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tokenizer) + 5,  # exercise the out-of-tokenizer mask
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=8192,
                eos_token_id=tokenizer.eos_token_id,
            )
        )
        return base.float().to("cpu"), tokenizer, {"id": "tiny-random-qwen3", "revision": None}
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32

    tokenizer = AutoTokenizer.from_pretrained(cfg.id, revision=cfg.revision)
    base = AutoModelForCausalLM.from_pretrained(
        cfg.id,
        revision=cfg.revision,
        dtype=getattr(torch, cfg.dtype),
        attn_implementation="sdpa",
        # On CUDA the default downloads third-party kernels when training starts, which
        # changes the numerics between sampling and PPO.
        use_kernels=False,
    ).to(pick_device(cfg.device))
    if cfg.float32_logits and base.dtype != torch.float32:
        base.set_output_embeddings(Float32Head(base.get_output_embeddings()))
    if getattr(base.config, "attention_dropout", 0.0):
        raise ValueError("backbone attention dropout must be zero")
    return base, tokenizer, {"id": cfg.id, "revision": getattr(base.config, "_commit_hash", None)}


def make_actor(config, opponent_banks: int = 0):
    """Returns (actor, bank, model_info); bank is None for the model-free policy."""
    m = config.model
    if m.backend == "random":
        return RandomPolicy(), None, {"id": "random-policy", "revision": None}
    base, tokenizer, info = load_backbone(m, config.seed)
    bank = AdapterBank(base, m, seed=config.seed, opponent_banks=opponent_banks)
    if m.gradient_checkpointing:
        # Active only in train mode, i.e. inside AdapterBank.training().
        bank.model.base_model.model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    actor = LMActor(
        bank,
        tokenizer,
        max_context_tokens=m.max_context_tokens,
        max_new_tokens=config.communication.max_new_tokens,
        temperature=config.communication.temperature,
        choice_temperature=m.choice_temperature,
        max_batch=m.max_batch,
        mixed_adapters=m.mixed_adapter_inference,
        memory_messages=config.environment.memory_include_messages,
        exact=m.logp_mode == "exact",
        phase_temperature={
            PROPOSAL: m.proposal_temperature,
            VOTE: m.vote_temperature,
            DISCUSS: config.deliberation.public_temperature,
            EVALUATE: config.deliberation.private_temperature,
        },
        phase_tokens={
            DISCUSS: config.deliberation.public_tokens,
            EVALUATE: config.deliberation.private_tokens,
        },
        prompt_style=m.prompt_style,
    )
    return actor, bank, info

