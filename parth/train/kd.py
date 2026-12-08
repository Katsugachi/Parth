import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

ALPHA = 0.5


class KDMemoryConfig(LlamaConfig):
    model_type = "parth_kd_memory"

    def __init__(self, memory_buckets=8192, memory_width=192, **kwargs):
        super().__init__(**kwargs)
        self.memory_buckets = memory_buckets
        self.memory_width = memory_width


class KDMemoryLM(LlamaForCausalLM):
    config_class = KDMemoryConfig

    def __init__(self, config):
        super().__init__(config)
        self.bigram = nn.Embedding(config.memory_buckets, config.memory_width)
        self.trigram = nn.Embedding(config.memory_buckets, config.memory_width)
        self.memory_out = nn.Linear(config.memory_width, config.hidden_size, bias=False)
        self._init_weights(self.bigram)
        self._init_weights(self.trigram)
        nn.init.zeros_(self.memory_out.weight)

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if input_ids is None or inputs_embeds is not None or kwargs.get("past_key_values") is not None:
            raise ValueError("n-gram memory requires input IDs and uncached decoding")
        previous = F.pad(input_ids[:, :-1], (1, 0), value=self.config.eos_token_id)
        older = F.pad(previous[:, :-1], (1, 0), value=self.config.eos_token_id)
        bigram = (previous * 1_009_513 ^ input_ids * 16_777_619) % self.config.memory_buckets
        trigram = (previous * 1_009_513 ^ input_ids * 16_777_619 ^ older * 2_166_136_261)
        trigram = trigram % self.config.memory_buckets
        valid = previous != self.config.eos_token_id
        history = (self.bigram(bigram) * valid.unsqueeze(-1)
                   + self.trigram(trigram) * (valid & (older != self.config.eos_token_id)).unsqueeze(-1))
        kwargs["use_cache"] = False
        return super().forward(attention_mask=attention_mask,
                               inputs_embeds=self.model.embed_tokens(input_ids) + self.memory_out(history),
                               **kwargs)


def register_memory_model():
    AutoConfig.register(KDMemoryConfig.model_type, KDMemoryConfig, exist_ok=True)
    AutoModelForCausalLM.register(KDMemoryConfig, KDMemoryLM, exist_ok=True)


def proxy(arm):
    config = KDMemoryConfig if arm == "c" else LlamaConfig
    cls = KDMemoryLM if arm == "c" else LlamaForCausalLM
    return cls(config(vocab_size=49_152, hidden_size=384, intermediate_size=1024, num_hidden_layers=7,
                      num_attention_heads=6, num_key_value_heads=3, max_position_embeddings=512,
                      rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=0, pad_token_id=0,
                      tie_word_embeddings=True, use_cache=False, attn_implementation="sdpa"))


def topk_kl(logits, ids, teacher_logp):
    logits = logits.float()
    teacher_logp = teacher_logp.float()
    student_logp = logits.gather(-1, ids) - logits.logsumexp(dim=-1, keepdim=True)
    student_tail = (1 - student_logp.exp().sum(dim=-1)).clamp_min(1e-7)
    teacher_logp = teacher_logp - teacher_logp.logsumexp(dim=-1, keepdim=True).clamp_min(0)
    teacher_prob = teacher_logp.exp()
    teacher_tail = (1 - teacher_prob.sum(dim=-1)).clamp_min(0)
    return ((teacher_prob * (teacher_logp - student_logp)).sum(dim=-1)
            + torch.xlogy(teacher_tail, teacher_tail) - teacher_tail * student_tail.log()).mean()


def loss_for(logits, targets, ids=None, logp=None):
    ce = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
    return ce if ids is None else (1 - ALPHA) * ce + ALPHA * topk_kl(logits, ids, logp)
