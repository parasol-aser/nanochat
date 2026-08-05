"""
A number of functions that help with evaluating a base model.
"""
import math
import torch
import torch.distributed as dist


@torch.no_grad()
def evaluate_mtp(model, batches, steps, variant):
    """
    Greedy multi-token prediction metrics for MTP experiments (see dev/mtp_single_softmax_proposal.md).

    For each position, the model proposes two tokens per forward pass:
    - 'wce' (Variant A): top-1 of the softmax -> t+1, top-2 -> t+2
    - 'rot' (Variant B): argmax of frame 1 -> t+1, argmax of frame 2 -> t+2

    Returns a dict with:
    - top1_acc: greedy next-token accuracy (capability check, comparable to baseline)
    - second_acc: accuracy of the proposed t+2 token
    - pair_acc: both tokens correct — this is the greedy speculative acceptance rate,
      i.e. the fraction of forward passes that would emit 2 tokens instead of 1.
      Expected decode speedup factor is approximately 1 + pair_acc.
    """
    device = model.get_device()
    # counters: [top1_correct, n_valid1, second_correct, pair_correct, n_valid2]
    counts = torch.zeros(5, dtype=torch.int64, device=device)
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        logits1, logits2 = model(x, mtp=(variant, 0.0))
        pred1 = logits1.argmax(dim=-1)
        if variant == 'wce':
            pred2 = logits1.topk(2, dim=-1).indices[..., 1] # second-highest probability token
        else:
            pred2 = logits2.argmax(dim=-1)
        y2 = torch.cat([y[:, 1:], y.new_full((y.size(0), 1), -1)], dim=1) # t+2 targets
        valid1 = y >= 0
        valid2 = valid1 & (y2 >= 0)
        top1_ok = (pred1 == y) & valid1
        second_ok = (pred2 == y2) & valid2
        counts[0] += top1_ok.sum()
        counts[1] += valid1.sum()
        counts[2] += second_ok.sum()
        counts[3] += (top1_ok & second_ok).sum()
        counts[4] += valid2.sum()
    if dist.is_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    counts = counts.tolist()
    n1, n2 = max(counts[1], 1), max(counts[4], 1)
    return {
        "top1_acc": counts[0] / n1,
        "second_acc": counts[2] / n2,
        "pair_acc": counts[3] / n2,
    }

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    Instead of the naive 'mean loss', this function returns the bits per byte (bpb),
    which is a tokenization vocab size-independent metric, meaning you are still comparing
    apples:apples if you change the vocab size. The way this works is that instead of just
    calculating the average loss as usual, you calculate the sum loss, and independently
    also the sum bytes (of all the target tokens), and divide. This normalizes the loss by
    the number of bytes that the target tokens represent.

    The added complexity is so that:
    1) All "normal" tokens are normalized by the length of the token in bytes
    2) No special tokens (e.g. <|bos|>) are included in the metric - they are masked out.
    3) No actively masked tokens (using ignore_index of e.g. -1) are included in the metric.

    In addition to evaluate_loss, we need the token_bytes tensor:
    It is a 1D tensor of shape (vocab_size,), indicating the number of bytes for
    each token id, or 0 if the token is to not be counted (e.g. special tokens).
    """
    # record the losses
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none') # (B, T)
        loss2d = loss2d.view(-1) # flatten
        y = y.view(-1) # flatten
        if (y.int() < 0).any(): # mps does not currently have kernel for < 0 for int64, only int32
            # slightly more complex code path if some target tokens are ignore_index (e.g. -1)
            # any target token < 0 is to be ignored: do NOT index token_bytes with negatives
            valid = y >= 0
            y_safe = torch.where(valid, y, torch.zeros_like(y))
            # map valid targets to their byte length; ignored targets contribute 0 bytes
            num_bytes2d = torch.where(
                valid,
                token_bytes[y_safe],
                torch.zeros_like(y, dtype=token_bytes.dtype)
            )
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
        else:
            # fast path: no ignored targets, safe to index directly
            num_bytes2d = token_bytes[y]
            total_nats += (loss2d * (num_bytes2d > 0)).sum()
            total_bytes += num_bytes2d.sum()
    # sum reduce across all ranks
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    if world_size > 1:
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    # move both to cpu, calculate bpb and return
    total_nats = total_nats.item()
    total_bytes = total_bytes.item()
    if total_bytes == 0:
        return float('inf')
    bpb = total_nats / (math.log(2) * total_bytes)
    return bpb
