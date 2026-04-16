# Character-Level Text Generation Models with PyTorch

This project builds, trains, and compares two fundamental sequence models—an LSTM and a Transformer—from scratch using PyTorch for character-level text generation. It serves as an exploration into the inner workings of these architectures, training loops, and sampling techniques.

## Overview
- **LSTM (Long Short-Term Memory):** A recurrent architecture adept at holding state over sequences.
- **Transformer:** A self-attention-based model that dispenses with recurrence, implemented entirely from scratch without using `nn.Transformer` primitives.

## Structure
- `src/` contains all training, generation, and data preparation logic.
- `input/` stores the raw text dataset (Shakespeare's complete works is downloaded by default).
- `results/` holds final comparison artifacts, text JSON samples, and loss plots.
- `models/` holds the PyTorch trained weights.

## Running with Docker

This application is fully containerized.

1. Create a dataset (or let the data script download TinyShakespeare).
2. Train the LSTM model:
```bash
docker-compose run --rm app python src/train.py --model lstm
```

3. Train the Transformer model:
```bash
docker-compose run --rm app python src/train.py --model transformer
```

4. Generate the loss curves, samples, and report:
```bash
docker-compose run --rm app python src/plot_loss.py
docker-compose run --rm app python src/generate.py --evaluate_all
```

## Evaluation
Both models were trained on the TinyShakespeare dataset and evaluated based on perplexity and qualitative text generation. 

**Key Findings:**
* **LSTM:** Achieved a validation perplexity of **4.56**. It excelled at maintaining local phonetic structure and naturally closing punctuation.
* **Transformer:** Achieved a validation perplexity of **7.97**. While it required more data to match the LSTM's low-level character accuracy, its self-attention mechanism quickly learned the high-level structural formatting of the script (e.g., character names followed by colons).

For the complete quantitative and qualitative breakdown, including the effects of temperature sampling, please see `results/comparison_report.md`.
