import torch
import torchvision
import torchxrayvision as xrv

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_human_zero_shot(device):
    model = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device).eval()
    return model


def to_xrv_input(images_uint8):
    # (N, 224, 224) uint8 -> (N, 1, 224, 224) float em [-1024, 1024]
    x = torch.as_tensor(images_uint8, dtype=torch.float32).unsqueeze(1)
    return (2 * (x / 255.0) - 1.0) * 1024


@torch.no_grad()
def predict(model, x, device, batch_size=64):
    outs = [model(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(outs).numpy()


def to_imagenet_input(images_uint8):
    # (N, 224, 224) uint8 -> (N, 3, 224, 224) com a normalização do ImageNet
    x = torch.as_tensor(images_uint8, dtype=torch.float32).unsqueeze(1) / 255.0
    return (x.repeat(1, 3, 1, 1) - IMAGENET_MEAN) / IMAGENET_STD


def load_feature_extractor(init, device):
    """Rede congelada que devolve as 1.024 características (ReLU + média global)."""
    if init == "humana":
        model = xrv.models.DenseNet(weights="densenet121-res224-chex")
        forward, prep = model.features2, to_xrv_input
    elif init == "imagenet":
        model = torchvision.models.densenet121(weights="IMAGENET1K_V1")
        model.classifier = torch.nn.Identity()
        forward, prep = model, to_imagenet_input
    else:
        raise ValueError(init)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return forward, prep


@torch.no_grad()
def extract(forward, x, device, batch_size=64):
    outs = [forward(x[i:i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(outs).numpy()
