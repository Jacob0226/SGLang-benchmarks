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
        acc ^= tl.load(x_ptr + offs, mask=offs < n, other=0, cache_modifier=".cg")
    tl.store(out_ptr + pid * BLOCK + tl.arange(0, BLOCK), acc)


def bench(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps * 1e-3


torch.cuda.set_device(0)
for nbytes in (938_000_000, 1 << 30, 4 << 30):
    n = nbytes // 4
    x = torch.randint(0, 1 << 30, (n,), dtype=torch.int32, device="cuda")
    best = (0, None)
    for block in (1024, 2048, 4096):
        for progs in (256, 512, 1024, 2048, 4096):
            iters = triton.cdiv(n, block * progs)
            out = torch.empty(progs * block, dtype=torch.int32, device="cuda")
            for warps in (4, 8):
                t = bench(lambda: _read[(progs,)](x, out, n, BLOCK=block, ITERS=iters, num_warps=warps))
                bw = nbytes / t / 1e12
                if bw > best[0]:
                    best = (bw, (block, progs, warps, t * 1e6))
    print(f"{nbytes / 1e6:.0f} MB read: best {best[0]:.2f} TB/s (BLOCK, programs, warps, us) = {best[1]}")
    del x
