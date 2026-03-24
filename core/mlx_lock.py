"""Global lock to serialize MLX Metal GPU access.

MLX is not thread-safe when multiple models use Metal concurrently.
All MLX inference calls must acquire this lock.
"""
import threading

mlx_gpu_lock = threading.Lock()
