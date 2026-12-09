import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .chat import SFT, TARGET
from .data import Batches
from .session import train


class CausalLM(nn.Module):
    def __init__(self, model):
        super().__init__()
        h, f = model.width, model.intermediate
        self.heads = model.heads
        self.qkv_widths = model.qkv_widths
        self.kv_groups = self.heads // model.key_value_heads
        self.embed = nn.Embedding(model.vocab, h)
        self.blocks = nn.ModuleList(nn.ModuleDict({
            "attn_norm": nn.RMSNorm(h, eps=1e-5),
            "ffn_norm": nn.RMSNorm(h, eps=1e-5),
            "qkv": nn.Linear(h, sum(self.qkv_widths), bias=False),
            "out": nn.Linear(h, h, bias=False),
            "gate_up": nn.Linear(h, 2 * f, bias=False),
            "down": nn.Linear(f, h, bias=False),
        }) for _ in range(model.layers))
        self.final_norm = nn.RMSNorm(h, eps=1e-5)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        d = h // model.heads
        angles = torch.arange(model.length)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
        self.register_buffer("sin", angles.sin().half(), persistent=False)
        self.register_buffer("cos", angles.cos().half(), persistent=False)

    def rotary(self, x):
        a, b = x.chunk(2, dim=-1)
        sin, cos = self.sin[:x.shape[-2]], self.cos[:x.shape[-2]]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def stack(self):
        return self.blocks

    def forward(self, data, last_only=False):
        def norm(layer, x):
            return layer(x.float()).half()

        x = self.embed(data).half()
        for block in self.stack():
            d = x.shape[-1] // self.heads
            q, k, v = (t.reshape(*data.shape, -1, d).transpose(1, 2)
                       for t in block["qkv"](norm(block["attn_norm"], x)).split(self.qkv_widths, dim=-1))
            q, k = self.rotary(q), self.rotary(k)
            if self.kv_groups > 1:
                k = k.repeat_interleave(self.kv_groups, dim=1)
                v = v.repeat_interleave(self.kv_groups, dim=1)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + block["out"](a.transpose(1, 2).reshape(x.shape))
            gate, up = block["gate_up"](norm(block["ffn_norm"], x)).chunk(2, dim=-1)
            x = x + block["down"](F.silu(gate) * up)
        return F.linear(norm(self.final_norm, x[:, -1:] if last_only else x), self.embed.weight)


def sft_inputs(data):
    supervised = data[:, 1:] >= TARGET
    end = (supervised * torch.arange(1, data.shape[1], device=data.device)).max().item()
    ids = data[:, :end + 1] & (TARGET - 1)
    mask = supervised[:, :end]
    return ids, ids[:, 1:].masked_fill(~mask, -100), mask.sum()


class CudaDriver:
    def __init__(self, rank, args, session):
        self.rank = rank
        self.device = torch.device("cuda", rank)
        self.network = CausalLM(session.model).to(self.device)
        self.sft = session.identity.get("objective") == SFT
        self.save_rng = getattr(args, "save_rng", False)
        assert sum(p.numel() for p in self.network.parameters()) == session.model.parameters
        self.optimizer = torch.optim.AdamW(self.network.parameters(), betas=(0.9, 0.999), weight_decay=0.01,
                                           fused=True)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        if session.base is not None:
            state = torch.load(session.base, map_location="cpu", weights_only=True)
            self.network.load_state_dict(state["model"])
        elif session.state is not None:
            state = torch.load(session.state, map_location="cpu", weights_only=True)
            self.network.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            if self.save_rng:
                torch.set_rng_state(state["cpu_rng"])
                torch.cuda.set_rng_state(state["cuda_rng"], device=self.device)
        self.ddp = nn.parallel.DistributedDataParallel(self.network, device_ids=[rank], broadcast_buffers=False,
                                                       gradient_as_bucket_view=True)
        self.data = torch.empty((args.devices, args.batch_per_device, session.model.length + 1),
                                device=self.device, dtype=torch.long)
        self.flags = torch.empty(2, device=self.device, dtype=torch.int32)

    def sync_flags(self, stop, save):
        if self.rank == 0:
            self.flags[0] = stop
            self.flags[1] = save
        dist.broadcast(self.flags, src=0)
        return self.flags.tolist()

    def save(self, path):
        state = {"model": self.network.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scaler": self.scaler.state_dict()}
        if self.save_rng:
            state.update(cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device))
        torch.save(state, path)

    def step(self, batch, lr):
        if self.rank == 0:
            self.data.copy_(torch.from_numpy(batch.astype("int64")).view_as(self.data))
        dist.broadcast(self.data, src=0)
        data = self.data[self.rank]
        if self.sft:
            ids, targets, count = sft_inputs(data)
            dist.all_reduce(count)
        else:
            ids, targets = data, data[:, 1:]
        self.optimizer.param_groups[0]["lr"] = lr
        for _ in range(8):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = self.ddp(ids[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1),
                                       reduction="sum" if self.sft else "mean")
                if self.sft:
                    loss = loss * dist.get_world_size() / count
            scale = self.scaler.get_scale()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= scale:
                break
        else:
            raise RuntimeError("FP16 repeatedly overflowed on the same batch")
        loss = loss.detach()
        dist.all_reduce(loss, op=dist.ReduceOp.AVG)
        return loss.item()


def worker(rank, args, session, runs, checkpoints, port):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.manual_seed(args.seed)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=args.devices, device_id=torch.device("cuda", rank))
    try:
        driver = CudaDriver(rank, args, session)
        source = Batches(runs, args.scratch) if rank == 0 else None
        train(args, session, source, checkpoints if rank == 0 else None, driver)
    finally:
        dist.destroy_process_group()
