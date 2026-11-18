import logging
import os
import platform
import socket

from citerec.config import Config

log = logging.getLogger(__name__)

SLURM_VARIABLES = ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES")


def log_environment(config: Config) -> None:
    """Log the machine, Slurm job and GPU this run is using, warning if SPECTER2 won't get CUDA."""

    # Import torch lazily so status checks stay fast
    import torch

    from citerec.retrieval.specter2 import pick_device

    log.info("host: %s, python %s, torch %s", socket.gethostname(), platform.python_version(), torch.__version__)
    log.info("output: %s", config.output_dir)

    slurm = {name: os.environ[name] for name in SLURM_VARIABLES if name in os.environ}
    if slurm:
        log.info("slurm: %s", ", ".join(f"{name}={value}" for name, value in slurm.items()))

    # Describe each visible GPU
    if torch.cuda.is_available():
        log.info("cuda %s, cudnn %s, %d GPU(s)", torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.device_count())
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            log.info(
                "  cuda:%d %s, %.1f GiB, compute %d.%d",
                index,
                properties.name,
                properties.total_memory / 2**30,
                properties.major,
                properties.minor,
            )

    # Report the device SPECTER2 will actually use
    configured = config.specter2.device
    device = pick_device(torch) if configured == "auto" else configured
    log.info("specter2 device: %s (configured: %s)", device, configured)
    if not device.startswith("cuda"):
        log.warning("specter2 will NOT run on CUDA; embedding the full corpus will be very slow")
