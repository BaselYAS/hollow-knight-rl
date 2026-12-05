from .client import HkClient
from .env import HkGymEnv

try:
    import gymnasium as _gym
    _gym.register(id="HkGym-Hornet-v0", entry_point="hkgym.env:HkGymEnv")
except Exception:  # pragma: no cover
    pass

__all__ = ["HkClient", "HkGymEnv"]
