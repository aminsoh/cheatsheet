# ##### Classification Metrics #####

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score,
)
import numpy as np

print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"F1 macro: {f1_score(y_true, y_pred, average='macro'):.4f}")
print(classification_report(y_true, y_pred, target_names=class_names))

# AUC-ROC (multiclass)
auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')

# ##### Regression Metrics #####

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae  = mean_absolute_error(y_true, y_pred)
r2   = r2_score(y_true, y_pred)

# ##### Plotting #####

import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, ConfusionMatrixDisplay

RocCurveDisplay.from_predictions(y_true, y_prob)
plt.savefig("roc.png", dpi=150, bbox_inches='tight')

ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=class_names)
plt.savefig("cm.png", dpi=150, bbox_inches='tight')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(train_losses, label='train'); ax1.plot(val_losses, label='val'); ax1.legend()
ax2.plot(train_accs,   label='train'); ax2.plot(val_accs,   label='val'); ax2.legend()
plt.tight_layout()
plt.savefig("training.png", dpi=150)
