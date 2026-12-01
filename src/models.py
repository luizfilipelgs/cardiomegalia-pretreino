import torch
import torchxrayvision as xrv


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
