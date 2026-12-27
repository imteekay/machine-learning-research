"""Restricted unpickling: the Geneformer dictionaries hold plain dicts and numpy scalars,
so only the numpy scalar/dtype constructors are allowed and every other global is refused."""

import pickle

_ALLOWED = {
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"), ("numpy", "dtype"),
}


class _Plain(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def load_plain(path):
    with open(path, "rb") as fh:
        return _Plain(fh).load()
