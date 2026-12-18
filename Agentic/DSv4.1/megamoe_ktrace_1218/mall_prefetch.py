import torch
import triton
import triton.language as tl


@triton.jit
def _read(x_ptr, out_ptr, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(ITERS):
        offs = (pid + i * nprog) * BLOCK + tl.arange(0, BLOCK)
        acc ^= tl.load(x_ptr + offs, mask=offs < n, other=0)
    tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc)


BLOCK, PROGS = 2048, 256
out = None


def read(x):
    n = x.numel()
    _read[(PROGS,)](x, out, n, BLOCK=BLOCK, ITERS=triton.cdiv(n, BLOCK * PROGS), num_warps=4)


def timed(pre, main, reps=30):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        flush()
        pre()
        s.record()
        main()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


torch.cuda.set_device(0)
out = torch.empty(PROGS * BLOCK, dtype=torch.int32, device="cuda")
w = torch.randint(0, 1 << 30, (938_000_000 // 4,), dtype=torch.int32, device="cuda")
junk = torch.randint(0, 1 << 30, ((1 << 30) // 4,), dtype=torch.int32, device="cuda")


def flush():
    read(junk)


for _ in range(3):
    read(w)
print(f"read 938 MB after a 1 GiB flush: {timed(lambda: None, lambda: read(w)):.1f} us")
for mb in (64, 128, 192, 256, 320):
    k = mb * 1_000_000 // 4
    head, tail = w[:k], w[k:]
    t_all = timed(lambda: read(head), lambda: read(w))
    t_tail = timed(lambda: read(head), lambda: read(tail))
    t_head_hot = timed(lambda: read(head), lambda: read(head))
    t_head_cold = timed(lambda: None, lambda: read(head))
    print(f"prefetch first {mb} MB, then read all 938 MB: {t_all:.1f} us | {mb} MB cold {t_head_cold:.1f} us, "
          f"just prefetched {t_head_hot:.1f} us | rest alone {t_tail:.1f} us")
