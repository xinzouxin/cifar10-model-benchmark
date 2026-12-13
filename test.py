import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from models import (
    ResNet18, ResNet18_CBAM_V2, ConvNeXt_CIFAR, 
    build_swin_cifar10, VisionTransformer_CIFAR
)

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in tqdm(loader, desc="Test", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total

def main():
    parser = argparse.ArgumentParser(description="Test CIFAR-10 Model")
    parser.add_argument('--model', type=str, required=True, 
                        choices=['resnet18', 'resnet18_cbam', 'convnext', 'swin', 'vit'])
    parser.add_argument('--data_dir', type=str, default="./data", help="数据集根目录(包含 test)")
    parser.add_argument('--weights', type=str, required=True, help="模型权重路径(.pth)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Testing Model: {args.model}")

    # 加载数据
    test_dir = os.path.join(args.data_dir, 'test')
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    # 实例化模型
    if args.model == 'resnet18':
        model = ResNet18(num_classes=10)
    elif args.model == 'resnet18_cbam':
        model = ResNet18_CBAM_V2(num_classes=10)
    elif args.model == 'convnext':
        model = ConvNeXt_CIFAR(num_classes=10)
    elif args.model == 'swin':
        model = build_swin_cifar10(num_classes=10)
    elif args.model == 'vit':
        model = VisionTransformer_CIFAR(num_classes=10)

    model = model.to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    
    criterion = nn.CrossEntropyLoss()
    te_loss, te_acc = evaluate(model, test_loader, criterion, device)
    print(f"\n最终加载 {args.model} 测试结果 -> Loss: {te_loss:.4f}, Acc: {te_acc*100:.2f}%")

if __name__ == "__main__":
    main()