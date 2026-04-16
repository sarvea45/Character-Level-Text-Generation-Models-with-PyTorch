import json
import matplotlib.pyplot as plt
import os

def plot_loss():
    os.makedirs("results", exist_ok=True)
    
    lstm_path = "results/lstm_loss.json"
    transformer_path = "results/transformer_loss.json"
    
    if not os.path.exists(lstm_path) or not os.path.exists(transformer_path):
        print("Loss files not found. Ensure both models have been trained.")
        return
        
    with open(lstm_path, 'r') as f:
        lstm_loss = json.load(f)
        
    with open(transformer_path, 'r') as f:
        transformer_loss = json.load(f)
        
    plt.figure(figsize=(10, 6))
    plt.plot(lstm_loss, label='LSTM Model', color='blue')
    plt.plot(transformer_loss, label='Transformer Model', color='orange')
    
    plt.title('Training Loss per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Cross Entropy)')
    plt.legend()
    plt.grid(True)
    
    plt.savefig('results/loss_curves.png')
    plt.close()
    print("Saved loss curves to results/loss_curves.png")

if __name__ == "__main__":
    plot_loss()
