import timm

def build_swin_cifar10(num_classes=10):
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',  
        pretrained=False,
        num_classes=num_classes,
        img_size=32,           
        patch_size=2,          
        window_size=4,        
        embed_dim=64,          
        depths=(2, 2, 4),      
        num_heads=(4, 8, 16),  
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,    
    )
    return model