"""Plot training/validation loss curves and summary metrics."""
import numpy as np
import matplotlib.pyplot as plt

from config import LOSS_CURVE_PLOT_PATH


def plot_loss_curves(train_loss_history, val_loss_history, best_val_loss,
                      save_path=LOSS_CURVE_PLOT_PATH):
    epochs_ran = range(1, len(train_loss_history) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(epochs_ran, train_loss_history, label='Train Loss', color='#3b82f6')
    axes[0, 0].plot(epochs_ran, val_loss_history, label='Val Loss', color='#ef4444')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training vs Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    train_loss_deriv = np.gradient(train_loss_history)
    val_loss_deriv = np.gradient(val_loss_history)
    axes[0, 1].plot(epochs_ran, train_loss_deriv, label="d(Train Loss)/d(Epoch)", color='#3b82f6')
    axes[0, 1].plot(epochs_ran, val_loss_deriv, label="d(Val Loss)/d(Epoch)", color='#ef4444')
    axes[0, 1].axhline(0, color='gray', linewidth=0.8, linestyle='--')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Delta Loss')
    axes[0, 1].set_title('Loss Derivative (Rate of Convergence)')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(epochs_ran, train_loss_history, label='Train Loss', color='#3b82f6')
    axes[1, 0].plot(epochs_ran, val_loss_history, label='Val Loss', color='#ef4444')
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss (log scale)')
    axes[1, 0].set_title('Loss Curve (Log Scale)')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3, which='both')

    final_train = train_loss_history[-1]
    final_val = val_loss_history[-1]
    metrics_names = ['Final Train Loss', 'Final Val Loss', 'Best Val Loss']
    metrics_values = [final_train, final_val, best_val_loss]
    bars = axes[1, 1].bar(metrics_names, metrics_values, color=['#3b82f6', '#ef4444', '#10b981'])
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].set_title('Final Metrics Summary')
    for bar, val in zip(bars, metrics_values):
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         f'{val:.5f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()

    print(f"Final train loss : {final_train:.5f}")
    print(f"Final val loss   : {final_val:.5f}")
    print(f"Best val loss    : {best_val_loss:.5f}")
    print(f"Epochs trained   : {len(train_loss_history)}")

    gap = np.array(val_loss_history) - np.array(train_loss_history)
    print(f"Final train/val gap: {gap[-1]:.5f}  (rising gap = overfitting signal)")
