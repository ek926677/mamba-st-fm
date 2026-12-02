import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class StructuredTokens(nn.Module):
    def __init__(self, groups: list[list[int]], patch: int, width: int):
        super().__init__()
        if patch <= 0 or not groups or any(not group for group in groups):
            raise ValueError('Invalid token geometry')
        self.groups = groups
        self.patch = patch
        self.projection = nn.Linear(patch, width)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError('Expected batch by channel by time')
        x = F.pad(x, (0, (-x.shape[-1]) % self.patch))
        clusters = torch.stack([x[:, group].mean(dim=1) for group in self.groups], dim=1)
        patches = clusters.unfold(-1, self.patch, self.patch)
        patches = patches.permute(0, 2, 1, 3).flatten(1, 2)
        return self.projection(patches)


class SelectiveScan(nn.Module):
    def __init__(self, width: int, descriptor_size: int):
        super().__init__()
        self.width = width
        self.delta = nn.Linear(width + descriptor_size, width)
        self.write = nn.Linear(width + descriptor_size, width, bias=False)
        self.read = nn.Linear(width, width, bias=False)
        self.log_decay = nn.Parameter(torch.zeros(width))

    def forward(self, tokens: Tensor, descriptor: Tensor) -> Tensor:
        batch, length, width = tokens.shape
        if width != self.width or descriptor.shape[0] != batch:
            raise ValueError('Incompatible token or descriptor shape')
        joined = torch.cat([tokens, descriptor[:, None, :].expand(-1, length, -1)], dim=-1)
        delta = F.softplus(self.delta(joined))
        write = self.write(joined)
        read = self.read(tokens)
        decay = -self.log_decay.exp()
        state = tokens.new_zeros(batch, width)
        outputs = []
        for t in range(length):
            state = torch.exp(delta[:, t] * decay) * state + delta[:, t] * write[:, t] * tokens[:, t]
            outputs.append(read[:, t] * state)
        return torch.stack(outputs, dim=1)


class BidirectionalBlock(nn.Module):
    def __init__(self, width: int, descriptor_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.forward_scan = SelectiveScan(width, descriptor_size)
        self.reverse_scan = SelectiveScan(width, descriptor_size)
        self.mix = nn.Linear(2 * width, width)

    def forward(self, tokens: Tensor, descriptor: Tensor) -> Tensor:
        x = self.norm(tokens)
        forward = self.forward_scan(x, descriptor)
        backward = self.reverse_scan(x.flip(1), descriptor).flip(1)
        return tokens + self.mix(torch.cat([forward, backward], dim=-1))


class MotorModel(nn.Module):
    def __init__(self, groups: list[list[int]], channels: int, patch: int, classes: int,
                 width: int = 128, depth: int = 2):
        super().__init__()
        if sorted(i for group in groups for i in group) != list(range(channels)):
            raise ValueError('Groups must partition channels')
        self.groups = groups
        self.patch = patch
        self.descriptor_size = 2 * len(groups) + channels * (channels + 1) // 2
        self.tokenizer = StructuredTokens(groups, patch, width)
        self.blocks = nn.ModuleList([BidirectionalBlock(width, self.descriptor_size) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, classes)
        self.decoder = nn.Linear(width, 2)

    def encode(self, x: Tensor, descriptor: Tensor) -> Tensor:
        tokens = self.tokenizer(x)
        for block in self.blocks:
            tokens = block(tokens, descriptor)
        return self.norm(tokens)

    def forward(self, x: Tensor, descriptor: Tensor) -> Tensor:
        return self.head(self.encode(x, descriptor).mean(dim=1))

    def reconstruct(self, visible: Tensor, descriptor: Tensor) -> Tensor:
        encoded = self.encode(visible, descriptor)
        batch = visible.shape[0]
        patches = math.ceil(visible.shape[-1] / self.patch)
        return self.decoder(encoded).reshape(batch, patches, len(self.groups), 2).permute(0, 2, 3, 1)


def patch_targets(envelopes: Tensor, groups: list[list[int]], patch: int) -> Tensor:
    if envelopes.ndim != 4 or envelopes.shape[1] != 2:
        raise ValueError('Expected batch by band by channel by time')
    x = F.pad(envelopes, (0, (-envelopes.shape[-1]) % patch))
    return torch.stack([x[:, :, group].mean(dim=2).unfold(-1, patch, patch).mean(dim=-1)
                        for group in groups], dim=1)


def factor_mask(shape: tuple[int, int, int, int], ratio: float, device: torch.device) -> Tensor:
    batch, groups, bands, patches = shape
    if not 0 < ratio < 1 or bands != 2:
        raise ValueError('Mask ratio must be between zero and one')
    axis_probability = ratio ** (1 / 3)
    cluster_mask = torch.rand(batch, groups, 1, 1, device=device) < axis_probability
    band_mask = torch.rand(batch, 1, bands, 1, device=device) < axis_probability
    time_mask = torch.rand(batch, 1, 1, patches, device=device) < axis_probability
    mask = cluster_mask & band_mask & time_mask
    if not mask.any():
        mask.reshape(-1)[0] = True
    return mask


def mask_input(x: Tensor, mask: Tensor, groups: list[list[int]], patch: int) -> Tensor:
    visible = x.clone()
    for group_index, group in enumerate(groups):
        for time_index in range(mask.shape[-1]):
            blocked = mask[:, group_index, :, time_index].any(dim=1)
            start = time_index * patch
            end = min(start + patch, x.shape[-1])
            visible[:, group, start:end] *= (~blocked)[:, None, None]
    return visible


def masked_loss(prediction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape or not mask.any():
        raise ValueError('Mask, target and prediction must have matching nonempty shapes')
    return ((prediction - target).square() * mask).sum() / mask.sum()
