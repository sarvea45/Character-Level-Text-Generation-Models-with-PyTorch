import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, n_layers):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # 1. Embedding Layer: Converts character integers to dense vectors.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # 2. LSTM Layer: Processes the sequence of embeddings.
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, n_layers, batch_first=True)

        # 3. Fully Connected Layer: Maps LSTM output to vocabulary space.
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden):
        # Forward pass logic
        embeds = self.embedding(x)
        lstm_out, hidden = self.lstm(embeds, hidden)
        
        # Reshape lstm_out into a 2D tensor for the linear layer
        # Output is (batch_size * sequence_length, hidden_dim)
        lstm_out_flat = lstm_out.contiguous().view(-1, self.hidden_dim)
        
        # We also want to maintain the 3D shape (batch_size, sequence_length, vocab_size)
        # So we reshape back after linear, or we can just apply linear to 3D and it auto handles it
        # The prompt says: lstm_out = lstm_out.contiguous().view(-1, self.hidden_dim); out = self.fc(lstm_out)
        out = self.fc(lstm_out_flat)
        return out, hidden

    def init_hidden(self, batch_size, device="cpu"):
        # Initialize hidden state and cell state for the LSTM
        weight = next(self.parameters()).data
        hidden = (weight.new(self.n_layers, batch_size, self.hidden_dim).zero_().to(device),
                  weight.new(self.n_layers, batch_size, self.hidden_dim).zero_().to(device))
        return hidden
