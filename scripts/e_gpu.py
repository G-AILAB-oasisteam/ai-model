"""Manual benchmark on an already authorized CUDA host. No cloud actions."""
import json
import time
import torch
import numpy as np
from scripts.e_infer import OUT, SEEDS, SIZES, weights, YoloBaseline


@torch.inference_mode()
def benchmark(seed,size):
    torch.cuda.empty_cache()
    model = YoloBaseline(str(weights(seed)),size,'cuda').net.float().eval()
    torch.manual_seed(42)
    x = torch.rand(1,3,size,size,device='cuda')
    for _ in range(50):
        model(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(500):
        start = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    return dict(seed=seed,size_px=size,ms=np.mean(times),p95=np.percentile(times,95),
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for i,seed in enumerate(SEEDS):
        for size in SIZES[i:]+SIZES[:i]:
            with (OUT/f'gpu_{seed}_{size}.json').open('x') as f:
                json.dump(benchmark(seed,size),f)
