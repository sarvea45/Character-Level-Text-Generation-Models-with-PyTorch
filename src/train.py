import os
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from dotenv import load_dotenv
from prepare_data import load_or_prepare_data, get_batches
from model_lstm import LSTMModel
from model_transformer import TransformerModel

# Load .env
load_dotenv()

def train(model_type):
    # Hyperparameters
    learning_rate = float(os.getenv("LEARNING_RATE", 0.005))
    epochs = int(os.getenv("EPOCHS", 10))
    batch_size = int(os.getenv("BATCH_SIZE", 64))
    seq_length = int(os.getenv("SEQ_LENGTH", 100))
    model_save_dir = os.getenv("MODEL_SAVE_DIR", "models/")
    dataset_path = os.getenv("DATASET_PATH", "input/shakespeare.txt")
    
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    device = torch.device("cpu")
    
    print("Loading data...")
    train_data, val_data, vocab_size, char_to_int, int_to_char = load_or_prepare_data(
        filepath=dataset_path, 
        mappings_path=os.path.join(model_save_dir, "mappings.json")
    )
    
    if model_type == 'lstm':
        model = LSTMModel(vocab_size=vocab_size, embedding_dim=128, hidden_dim=256, n_layers=2).to(device)
    elif model_type == 'transformer':
        model = TransformerModel(vocab_size=vocab_size, d_model=128, num_heads=4, num_layers=2, d_ff=256, max_seq_length=500).to(device)
    else:
        raise ValueError("Invalid model type. Choose 'lstm' or 'transformer'.")
        
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    loss_history = []
    
    print(f"Starting training for {model_type.upper()}...")
    
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches = 0
        
        # Init hidden state for LSTM
        hidden = None
        if model_type == 'lstm':
            hidden = model.init_hidden(batch_size, device)
            
        for x, y in get_batches(train_data, batch_size, seq_length):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            
            if model_type == 'lstm':
                # Detach hidden states
                hidden = tuple([h.data for h in hidden])
                outputs, hidden = model(x, hidden)
            else:
                outputs = model(x)
                
            loss = criterion(outputs, y.reshape(-1))
            loss.backward()
            
            # Clip gradients to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            batches += 1
            
        avg_train_loss = epoch_loss / batches
        loss_history.append(avg_train_loss)
        
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_train_loss:.4f}")
        
    # Save model
    model_path = os.path.join(model_save_dir, f"{model_type}.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Saved {model_type} model to {model_path}")
    
    # Save loss history
    history_path = f"results/{model_type}_loss.json"
    with open(history_path, 'w') as f:
        json.dump(loss_history, f)
    print(f"Saved loss history to {history_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sequence Models")
    parser.add_argument("--model", type=str, choices=['lstm', 'transformer'], required=True, help="Model to train")
    args = parser.parse_args()
    
    train(args.model)
