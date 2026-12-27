"""Pure-PyTorch stand-in for the parts of xformers that VirTues-M2 imports (inference only).

xformers has no macOS wheel, so the real package cannot be installed on Apple silicon.
SwiGLU is deliberately absent: the repo then falls back to its own SwiGLUFFN.
"""
__version__ = "0.0.0+shim"
