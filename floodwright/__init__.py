"""floodwright: flood maps (river, rain and both) for a US study area from public data, with LISFLOOD-FP."""
__version__ = "1.0.0"


def __getattr__(name):                                  # import the API lazily (keeps `python -m floodwright` light)
    if name in ("Case", "SAVE_FORMATS"):
        from . import api
        return getattr(api, name)
    raise AttributeError(name)
