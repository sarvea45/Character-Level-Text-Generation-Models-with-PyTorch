# Model Comparison Report

### Perplexity Comparison
| Model | Validation Perplexity |
|---|---|
| LSTM | 4.56 |
| Mini-Transformer | 7.97 |

### Qualitative Analysis

**Effect of Temperature:**
- **Temperature 0.5 (Low):** Both models exhibit significant repetitiveness. The generated text is safer, sticking heavily to frequent character sequences, but sometimes lacking full coherence or falling into loops.
- **Temperature 1.0 (Medium):** This provides the best balance. The models closely mimic the structure of Shakespearean prose. Words are mostly real, and sentence structures follow a reasonably natural, theatrical rhythm.
- **Temperature 1.5 (High):** Outputs become highly erratic. The models invent words and punctuation sequences randomly. It demonstrates higher "creativity", but severely lacks coherence and introduces heavy grammatical errors.

**Model Differences:**
- **LSTM:** The recurrent state allows it to close quotes and parentheses quite naturally, and it typically strings words together with very solid local phonetic structure.
- **Transformer:** Demonstrates excellent ability to recall and associate tokens from longer ranges. Its self-attention mechanism quickly catches onto structural elements such as speaker names followed by colons, capturing the script format of the dataset.

