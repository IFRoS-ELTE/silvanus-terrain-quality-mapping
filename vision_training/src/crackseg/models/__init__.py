from .unet import UNet, build_model as build_small_unet, count_parameters


def build_model(cfg):
    if cfg.get("name", "unet") == "unet_vgg16":
        from .unet_vgg16 import UNetVGG16

        return UNetVGG16(freeze_encoder=cfg.get("freeze_encoder", False))
    return build_small_unet(cfg)

__all__ = ["UNet", "build_model", "count_parameters"]
