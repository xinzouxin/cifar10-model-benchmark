import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

# 导入拆分的模型
from models import (
    ResNet18, ResNet18_CBAM_V2, ConvNeXt_CIFAR, 
    build_swin_cifar10, VisionTransformer_CIFAR
)

def get_dataloaders(data_dir, batch_size=128, num_workers=4):
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader, train_dataset.classes

def get_optimizer_params(model, weight_decay):
    """
    参数分组：将偏置(bias)和LayerNorm权重排除在weight decay之外。
    这对于 Transformer (ViT/Swin) 和 ConvNeXt 是极其重要的最佳实践。
    """
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if len(param.shape) == 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
            
    return [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': no_decay_params, 'weight_decay': 0.0}
    ]

def train_one_epoch(model, loader, criterion, optimizer, device, scheduler=None, step_per_batch=False, clip_grad=None):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, targets in tqdm(loader, desc="Train", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        
        # 梯度裁剪
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
            
        optimizer.step()
        
        # OneCycleLR 必须在每个 batch 后更新
        if scheduler and step_per_batch:
            scheduler.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)
    return running_loss / total, correct / total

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
    parser = argparse.ArgumentParser(description="CIFAR-10 Model Training Benchmark")
    parser.add_argument('--model', type=str, required=True, 
                        choices=['resnet18', 'resnet18_cbam', 'convnext', 'swin', 'vit'],
                        help="选择要训练的模型")
    parser.add_argument('--data_dir', type=str, default="./data", help="数据集根目录(包含 train 和 test)")
    parser.add_argument('--save_dir', type=str, default="./weights", help="模型权重保存路径")
    parser.add_argument('--epochs', type=int, default=50, help="训练轮数")
    parser.add_argument('--batch_size', type=int, default=128, help="批次大小")
    args = parser.parse_args()

    # 创建目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs("results_curves", exist_ok=True) 
    
    best_model_path = os.path.join(args.save_dir, f"{args.model}_best.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Training Model: {args.model}")

    train_loader, test_loader, classes = get_dataloaders(args.data_dir, args.batch_size)
    print(f"类别: {classes}")
    
    criterion = nn.CrossEntropyLoss()
    clip_grad = None  # 默认关闭梯度裁剪
    step_per_batch = False # 默认按 epoch 更新学习率
    
    # ================= 实例化模型与优化器配置 =================
    if args.model in ['resnet18', 'resnet18_cbam']:
        model = ResNet18(num_classes=10).to(device) if args.model == 'resnet18' else ResNet18_CBAM_V2(num_classes=10).to(device)
        # 传统 CNN 习惯用 SGD
        optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        
    elif args.model == 'convnext':
        model = ConvNeXt_CIFAR(num_classes=10).to(device)
        # 现代 CNN 使用 AdamW + 参数分组
        optimizer = optim.AdamW(get_optimizer_params(model, weight_decay=0.05), lr=1e-3)
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=args.epochs, pct_start=0.1)
        step_per_batch = True
        
    elif args.model == 'swin':
        model = build_swin_cifar10(num_classes=10).to(device)
        optimizer = optim.AdamW(get_optimizer_params(model, weight_decay=0.05), lr=7e-4)
        warmup_epochs = 5
        
        # 注意：LambdaLR 传进来的 step 就是 epoch（因为我们设置 step_per_batch=False）
        def lr_lambda(epoch):
            if epoch < warmup_epochs: 
                return float(epoch + 1) / warmup_epochs
            progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
            return 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)))
            
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        clip_grad = 5.0  # Swin 开启梯度裁剪
        
    elif args.model == 'vit':
        model = VisionTransformer_CIFAR(num_classes=10, drop_rate=0.1).to(device)
        optimizer = optim.AdamW(get_optimizer_params(model, weight_decay=0.05), lr=1e-3)
        scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, steps_per_epoch=len(train_loader), epochs=args.epochs, pct_start=0.1)
        step_per_batch = True

    # 打印参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model} 参数量: {total_params / 1e6:.2f} M")

    best_acc = 0.0
    train_losses, test_losses, test_accs = [], [], []

    for epoch in range(1, args.epochs + 1):
        print(f"\n===== Epoch {epoch}/{args.epochs} =====")
        
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, 
            scheduler=scheduler, step_per_batch=step_per_batch, clip_grad=clip_grad
        )
        
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        
        # 如果不是按 batch 更新，则在 epoch 结束时更新学习率
        if not step_per_batch:
            scheduler.step()

        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        test_accs.append(te_acc)

        print(f"Train Loss: {tr_loss:.4f} | Train Acc: {tr_acc*100:.2f}%")
        print(f"Test  Loss: {te_loss:.4f} | Test  Acc: {te_acc*100:.2f}%")
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Current LR: {current_lr:.6f}")

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"✔ 保存最佳模型，Test Acc = {best_acc*100:.2f}% -> {best_model_path}")

    print(f"\n训练完成，最佳测试准确率: {best_acc*100:.2f}%")

    # 绘制曲线并保存
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.title(f"{args.model} Loss")
    plt.subplot(1, 2, 2)
    plt.plot([a * 100 for a in test_accs], label="Test Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)"); plt.legend(); plt.title(f"{args.model} Acc")
    plt.tight_layout()
    
    curve_save_path = os.path.join("results_curves", f"{args.model}_curves.png")
    plt.savefig(curve_save_path)
    plt.close()
    print(f"曲线图已保存至: {curve_save_path}")

if __name__ == "__main__":
    main()