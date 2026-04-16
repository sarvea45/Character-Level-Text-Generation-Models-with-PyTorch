import os
import json
import urllib.request
import torch
import numpy as np

def download_data(filepath="input/shakespeare.txt"):
    if not os.path.exists(filepath):
        print(f"Downloading dataset to {filepath}...")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, filepath)
    
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    return text

def prepare_mappings(text, mappings_path="models/mappings.json"):
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    char_to_int = {ch: i for i, ch in enumerate(chars)}
    int_to_char = {i: ch for i, ch in enumerate(chars)}
    
    os.makedirs(os.path.dirname(mappings_path), exist_ok=True)
    with open(mappings_path, 'w', encoding="utf-8") as f:
        json.dump({
            'char_to_int': char_to_int,
            'int_to_char': int_to_char,
            'vocab_size': vocab_size
        }, f)
        
    return char_to_int, int_to_char, vocab_size

def get_encoded_data(text, char_to_int):
    encoded = np.array([char_to_int[c] for c in text])
    return torch.tensor(encoded, dtype=torch.long)

def get_batches(data, batch_size, seq_length):
    # data: torch tensor of (N,)
    n_batches = len(data) // (batch_size * seq_length)
    if n_batches == 0:
        raise ValueError("Data is too small for the given batch size and seq length")
        
    # truncate data
    data = data[:n_batches * batch_size * seq_length]
    data = data.view(batch_size, -1) # (batch_size, n_batches * seq_length)
    
    for n in range(0, data.size(1) - seq_length, seq_length):
        x = data[:, n:n+seq_length]
        y = data[:, n+1:n+seq_length+1]
        yield x, y

def load_or_prepare_data(filepath="input/shakespeare.txt", mappings_path="models/mappings.json"):
    text = download_data(filepath)
    # 90% train, 10% test split
    n = int(0.9 * len(text))
    train_text = text[:n]
    val_text = text[n:]
    
    char_to_int, int_to_char, vocab_size = prepare_mappings(text, mappings_path)
    
    train_data = get_encoded_data(train_text, char_to_int)
    val_data = get_encoded_data(val_text, char_to_int)
    
    return train_data, val_data, vocab_size, char_to_int, int_to_char

if __name__ == "__main__":
    # Test script directly
    train, val, vocab, stoi, itos = load_or_prepare_data()
    print(f"Vocab size: {vocab}")
    print(f"Train size: {train.size(0)} characters")
    print(f"Val size: {val.size(0)} characters")
