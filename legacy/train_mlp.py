import torch
import numpy as np
from model_evaluation import evaluate_predictions
from mlp_model import BotMLP
from torch_data import train_loader, val_loader, device
from torch import nn

torch.manual_seed(42)
model = BotMLP().to(device)
model.train()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 5

for epoch in range(num_epochs):

    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in train_loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        # Forward Pass
        logits = model(batch_x)

        # TODO 1: Calculate Loss
        loss = criterion(logits, batch_y)

        # TODO 2: Clear gradients
        optimizer.zero_grad()

        # TODO 3: Backpropagation
        loss.backward()

        # TODO 4: Update parameters
        optimizer.step()

        batch_size = batch_x.size(0)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

    average_loss = total_loss / total_samples

    print(f"Epoch {epoch + 1}/{num_epochs} - Loss: {average_loss:.4f}")

# Validation
model.eval()

total_predicted_bots = 0
total_actual_bots = 0
total_val_samples = 0
total_tp = 0
total_fp = 0
total_fn = 0
total_tn = 0
all_preds = []
all_labels = []
all_bot_scores = []

with torch.no_grad():

    for batch_x, batch_y in val_loader:

        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        val_logits = model(batch_x)
        val_probs = torch.softmax(val_logits, dim=1)
        bot_probs = val_probs[:, 1]

        pred_labels = torch.argmax(val_probs, dim=1)


        predicted_bots = (pred_labels == 1).sum().item()
        actual_bots = (batch_y == 1).sum().item()

        total_predicted_bots += predicted_bots
        total_actual_bots += actual_bots
        total_val_samples += batch_x.size(0)

        # Count True Positives
        tp = ((pred_labels == 1) & (batch_y == 1)).sum().item()
        fp = ((pred_labels == 1) & (batch_y == 0)).sum().item()
        fn = ((pred_labels == 0) & (batch_y == 1)).sum().item()
        tn = ((pred_labels == 0) & (batch_y == 0)).sum().item()

        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_tn += tn

        all_preds.extend(pred_labels.cpu().tolist())

        all_labels.extend(batch_y.cpu().tolist())

        all_bot_scores.extend(bot_probs.cpu().tolist())

print("Validation samples:", total_val_samples)
print("Predicted Bots:", total_predicted_bots)
print("Actual Bots:", total_actual_bots)

y_true = np.where(
    np.array(all_labels) == 1,
    "bot",
    "human"
)

y_pred = np.where(
    np.array(all_preds) == 1,
    "bot",
    "human"
)

metrics = evaluate_predictions(
    y_true,
    y_pred,
    all_bot_scores
)

print("Bot F1:", metrics["bot_f1"])
print("Macro F1:", metrics["macro_f1"])
print("Bot AP:", metrics["bot_ap"])
