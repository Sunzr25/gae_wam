import os

import torch.distributed as dist


dist.init_process_group(backend="gloo")
rank = dist.get_rank()
world_size = dist.get_world_size()
print(
    f"torchrun rendezvous OK: rank={rank}/{world_size}, "
    f"master={os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
    flush=True,
)
dist.barrier()
dist.destroy_process_group()
