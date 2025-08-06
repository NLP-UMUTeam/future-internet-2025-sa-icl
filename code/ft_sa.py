from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error
from sklearn.model_selection import train_test_split

import torch
import random
import os
import json
import argparse

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

parser = argparse.ArgumentParser()
parser.add_argument('-m', type=int, help='Modelo a evaluar', required=True)
parser.add_argument('-y', type=int, help='Dataset a evaluar', required=True)
args = parser.parse_args()

if args.m == 0:
    model_path = "PlanTL-GOB-ES/roberta-base-bne" # MARIA
    model_name = "maria_ft"
elif args.m == 1:
    model_path = "dccuchile/bert-base-spanish-wwm-uncased" # BETO UNCASED
    model_name = "beto_un_ft"
elif args.m == 2:
    model_path = "dccuchile/bert-base-spanish-wwm-cased" # BETO CASED
    model_name = "beto_ca_ft"
elif args.m == 3:
    model_path = "bertin-project/bertin-roberta-base-spanish" # BERTIN
    model_name = "bertin_ft"
elif args.m == 4:
    model_path = "dccuchile/albert-base-spanish" # ALBETO
    model_name = "albeto_ft"
elif args.m == 5:
    model_path = "dccuchile/distilbert-base-spanish-uncased" # DISTILBETO
    model_name = "distilbeto_ft"

if args.y == 2:
    data = pd.read_csv("./data/sentiment_2022/train.csv", sep=";")
    data['Text'] = data['Title'].astype(str) + " " + data['Opinion'].astype(str)
    dataset_name = "22"
elif args.y == 3:
    data = pd.read_csv("./data/sentiment_2023/train.csv", sep=";", encoding="cp1252")
    data['Text'] = data['Title'].astype(str) + " " + data['Review'].astype(str)
    dataset_name = "23"
else:
    print("use 2 for 2022 dataset or 3 for 2023 dataset")
    exit()

num_labels = 5
id2label = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5"}
label2id = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

data['Polarity'] = data['Polarity'].astype(int) - 1  # Convert from 1–5 to 0–4

data_train, data_val = train_test_split(data, test_size=0.2, random_state=SEED)

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

def model_init():
    
    model = AutoModelForSequenceClassification.from_pretrained(model_path, 
                                                               num_labels=num_labels,
                                                               problem_type="single_label_classification")
    model.config.id2label = id2label
    model.config.label2id = label2id
    
    return model

tokenizer = AutoTokenizer.from_pretrained(model_path)

df_train = TextDataset(data_train["Text"].tolist(), data_train["Polarity"].tolist(), tokenizer)
df_val = TextDataset(data_val["Text"].tolist(), data_val["Polarity"].tolist(), tokenizer)

def compute_metrics(p):
    preds = p.predictions.argmax(axis=-1)
    labels = p.label_ids

    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "mae": mean_absolute_error(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0)
    }

    f1_per_class = f1_score(labels, preds, average=None, zero_division=0)
    precision_per_class = precision_score(labels, preds, average=None, zero_division=0)
    recall_per_class = recall_score(labels, preds, average=None, zero_division=0)

    for i, (f1, prec, rec) in enumerate(zip(f1_per_class, precision_per_class, recall_per_class)):
        metrics[f"f1_class_{i}"] = float(f1)
        metrics[f"precision_class_{i}"] = float(prec)
        metrics[f"recall_class_{i}"] = float(rec)

    return metrics

epochs = 15
batch_size = 16
lr = 3e-05
wd = 0.01

print(f"Training {model_name}")

training_args = TrainingArguments(
    output_dir=f".",
    
    eval_strategy="no",
    save_strategy="no",

    num_train_epochs=epochs,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    learning_rate=lr,
    weight_decay=wd,

    report_to="none"
)

trainer = Trainer(
    model=model_init(),
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=df_train,
    compute_metrics=compute_metrics
)

trainer.train()

predictions = trainer.predict(df_val)

preds = predictions.predictions.argmax(axis=-1)

df_preds = pd.DataFrame({
    "PredictedLabel": preds.tolist()
})

df_preds.to_csv(f"./results/{model_name}_{dataset_name}_predictions.csv", index=False)


metrics = compute_metrics(predictions)


with open("./results/" + model_name + "_" + dataset_name + "_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("End of " + model_name + " ft evaluation")