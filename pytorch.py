# ##### PyTorch Basics #####

import torch

# # Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.get_device_name(0))

# # Reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ##### Tensor Operations #####

x = torch.zeros(3, 4, device=device)
x = x.view(1, -1)
x = x.unsqueeze(0)
x_np = x.cpu().numpy()

# ##### Training Loop #####

model = model.to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(num_epochs):
    model.train()
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(batch_x), batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

# ##### Mixed Precision (torch 1.6+) #####

from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    output = model(batch_x)
    loss   = criterion(output, batch_y)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
