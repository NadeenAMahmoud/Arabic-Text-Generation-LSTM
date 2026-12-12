# Arabic Text Generation with RNN and LSTM Language Models

Character-level and word-level neural language models trained on a purpose-built Arabic astronomy corpus, comparing a SimpleRNN with an LSTM and inspecting generations at 10, 20 and 50 epochs.

Status: complete

---

## Overview

Arabic is morphologically rich: a single orthographic word can carry a prefix, a stem and several clitics. A character-level model can therefore produce valid words it never saw, while a word-level model works with a large, sparse vocabulary. This project trains both kinds on the same small, domain-specific corpus and compares a vanilla recurrent network with an LSTM at the character level.

## Corpus

| | |
|:--|:--|
| Source | 20 Arabic Wikipedia articles on astronomy and cosmology (black holes, dark matter, the Big Bang, the James Webb Space Telescope, gravitational waves, and others), retrieved with [`download_data.py`](download_data.py) |
| Cleaning | Diacritics (tashkeel) removed; everything outside the Arabic letter range replaced with a space; whitespace collapsed |
| Size | about 41,600 words (432 KB, UTF-8) in [`astronomy_data.txt`](astronomy_data.txt) |
| Licence | Wikipedia text is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the corpus file inherits that licence |

## Models

```mermaid
flowchart LR
    T["astronomy_data.txt"] --> K1["Character tokenizer<br/>window = 40 chars"]
    T --> K2["Word tokenizer<br/>window = 5 words"]
    K1 --> R["SimpleRNN ×2 (256)"]
    K1 --> L["LSTM ×2 (256)<br/>dropout 0.2"]
    K2 --> W["LSTM ×2 (256)<br/>dropout 0.2"]
    R & L & W --> S["Softmax over vocabulary<br/>greedy decoding"]
```

| | Character level ([`main.py`](main.py)) | Word level ([`main_word.py`](main_word.py)) |
|:--|:--|:--|
| Input | 40 preceding characters | 5 preceding words |
| Embedding | 50-d | 50-d |
| Recurrent layers | 2 × SimpleRNN (256), or 2 × LSTM (256) with dropout 0.2 | 2 × LSTM (256) with dropout 0.2 |
| Training | Adam, categorical cross-entropy, batch 256, 50 epochs | same |
| Checkpoints | epochs 10, 20, 50 | epochs 10, 20, 50 |

Generation ([`test.py`](test.py), [`test_word.py`](test_word.py)) is greedy: the most probable next token is appended repeatedly. Output is shaped with `arabic-reshaper` and `python-bidi` for correct right-to-left display in a terminal.

## Usage

```bash
pip install -r requirements.txt

# generate with the included checkpoints
python test.py        # e.g. model: lstm50.h5, seed: الثقب الأسود, length: 100
python test_word.py   # e.g. model: WordLevel_LSTM_epoch_50.h5, seed: نظرية الانفجار العظيم, length: 20

# retrain
python main.py        # character-level RNN and LSTM
python main_word.py   # word-level LSTM

# rebuild the corpus (needs: pip install wikipedia)
python download_data.py
```

**Checkpoint names.** `main.py` saves the LSTM as `LSTM_Dropout_epoch_{N}.h5`; the included files were renamed to `LSTM10.h5`, `lstm20.h5` and `lstm50.h5`. RNN and word-level files keep their generated names.

## Limitations

- **No held-out evaluation.** All models are fit on the full corpus, so there is no validation loss or perplexity, and no quantitative comparison between RNN and LSTM. Comparisons rest on reading generated samples.
- **Greedy decoding** tends to fall into repetition. Temperature or nucleus sampling would give a fairer picture of each model.
- **Word-level coverage.** A seed word that is absent from the training vocabulary is silently dropped by the tokenizer, which can leave the model with a shortened or empty input.
- **Repository size.** Nine `.h5` checkpoints make the repository about 300 MB. Hosting them as a GitHub Release asset or with Git LFS would keep clones light.

## Possible extensions

Hold out 10% of the corpus and report per-character perplexity at each checkpoint; add temperature sampling; compare a subword (BPE) tokenizer, which suits Arabic morphology better than whole words.
