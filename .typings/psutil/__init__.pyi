# What exo uses of psutil, which ships no types: the machine's memory (psutil's svmem, a
# named tuple; macOS and Linux fields alike)
from typing import NamedTuple

class svmem(NamedTuple):
    total: int
    available: int
    percent: float
    used: int
    free: int

def virtual_memory() -> svmem: ...
