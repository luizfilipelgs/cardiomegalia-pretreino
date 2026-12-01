import torch, torchvision
import torchxrayvision as xrv

print("torch", torch.__version__, "| cuda disponível:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(1024, 1024, device="cuda")
print("conta na GPU ok:", bool((x @ x).sum().item() != 0))

xrv.models.DenseNet(weights="densenet121-res224-chex")
print("pesos humanos ok")
torchvision.models.densenet121(weights="IMAGENET1K_V1")
print("pesos ImageNet ok")
