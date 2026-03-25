"""Optional PyTorch U-Net (requires ``pip install -r requirements-ml.txt``)."""


def __getattr__(name: str):
    if name == "UNetPerson":
        from .unet_person import UNetPerson

        return UNetPerson
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["UNetPerson"]
