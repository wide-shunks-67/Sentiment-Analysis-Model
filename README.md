# Customer Sentiment Analysis

A notebook project for three-class customer-review sentiment classification. It compares a custom Bidirectional LSTM with a pretrained Hugging Face sentiment pipeline.

## Project contents

- `sentiment_analysis.ipynb` — preprocessing, model training, plots, classification report, and example inference.
- `Customer_Sentiment.csv` — dataset used by the notebook.

## Model workflow

1. Map negative, neutral, and positive labels to three classes.
2. Lowercase and clean review text.
3. Tokenize to a 5,000-word vocabulary and pad sequences to 100 tokens.
4. Train an Embedding → Bidirectional LSTM → Dropout → Dense classifier for five epochs.
5. Compare example predictions with `cardiffnlp/twitter-roberta-base-sentiment`.

The notebook uses a random 80/20 split. It passes the 20% split as validation data during training and then reports metrics on that same split, so those results are not an independent test estimate.

## Results and limits

The saved notebook output reports precision, recall, and F1 rounded to **1.00** for all three classes on 5,000 examples. That unusually perfect result needs further investigation. The validation examples are reused for epoch selection, and the notebook does not show a duplicate or leakage audit or evaluation on an independent dataset. Do not present these values as evidence of real-world accuracy until the evaluation is redesigned and reproduced.

The pretrained transformer is demonstrated as a comparison path. Its result depends on the downloaded model and runtime environment.

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/wide-shunks-67/Sentiment-Analysis-Model.git
cd Sentiment-Analysis-Model
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook sentiment_analysis.ipynb
```

The notebook reads `Customer_Sentiment.csv` from the repository root. Hugging Face downloads the transformer model the first time that comparison cell runs.

## Next improvements

- Add a separate train, validation, and test split, with stratification.
- Audit duplicate and near-duplicate reviews and possible label leakage.
- Report class-level metrics and confusion matrix from a clean held-out test set.
- Record the dataset source and license.
- Save the tokenizer and model together if standalone inference is needed.

