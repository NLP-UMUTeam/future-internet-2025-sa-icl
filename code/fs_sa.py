from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sklearn.model_selection import train_test_split

import torch
import random
import argparse
import csv
import gc

import numpy as np
import pandas as pd

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

parser = argparse.ArgumentParser()
parser.add_argument('-m', type=int, help='Model to evaluate', required=True)
parser.add_argument('-y', type=int, help='Dataset to evaluate', required=True)
args = parser.parse_args()

if args.m == 0:
    model_path = "google/gemma-2-2b-it"
    model_name = "gemma_2_2b"
elif args.m == 1:
    model_path = "google/gemma-2-9b-it"
    model_name = "gemma_2_9b"
elif args.m == 2:
    model_path = "google/gemma-3-1b-it"
    model_name = "gemma_3_1b"
elif args.m == 3:
    model_path = "meta-llama/Llama-2-7b-chat-hf"
    model_name = "llama_2_7b"
elif args.m == 4:
    model_path = "meta-llama/Llama-3.1-8B-Instruct"
    model_name = "llama_3_1_8b"
elif args.m == 5:
    model_path = "meta-llama/Llama-3.2-3B-Instruct"
    model_name = "llama_3_2_3b"
elif args.m == 6:
    model_path = "Qwen/Qwen2.5-7B-Instruct"
    model_name = "qwen_2_5_7b"
elif args.m == 7:
    model_path = "Qwen/Qwen3-8B"
    model_name = "qwen_3_8b"
elif args.m == 8:
    model_path = "mistralai/Mixtral-8x7B-Instruct-v0.1"
    model_name = "mixtral"
elif args.m == 9:
    model_path = "mistralai/Mistral-7B-Instruct-v0.3"
    model_name = "mistral"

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

data_train, data_val = train_test_split(data, test_size=0.2, random_state=SEED)
    
if __name__ == '__main__':

    if model_path in {"mistralai/Mixtral-8x7B-Instruct-v0.1"}:

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
        ) 

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
        ).to(device)
    
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path).to(device)

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    initial_prompt = "Your task will be to classify a text that contains an opinion issued by a tourist. Each opinion's class is an integer between [1, 5], where 1 represents the most negative polarity and 5 the most positive.\nPlease respond only with a single label that you think fits the text best.\nHere are some examples given by experts:"
    
    examples = data_train.sample(n=5, random_state=SEED)

    for index, row in examples.iterrows():

        initial_prompt += "\n" + "Text: " + row["Text"] + "\nLabel: " + str(row["Polarity"]) + "\n"

    initial_prompt += "\nClassify the following piece of text:\n" 
    
    with open("./results/fs_" + model_name + "_" + dataset_name + "_responses.csv", mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["index", "response"])

    for index, row in data_val.iterrows():

        prompt = initial_prompt + row["Text"]

        if model_path in {"google/gemma-2-2b-it", "google/gemma-2-9b-it"}:

            conversation = [
                {"role": "user", "content": prompt},
            ]

            inputs = tokenizer.apply_chat_template(conversation, return_tensors="pt", return_dict=True).to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)
            
            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens = True).strip()

        elif model_path in {"google/gemma-3-1b-it"}:

            conversation = [
                [
                    {
                        "role": "system", 
                        "content": [{"type": "text", "text": "You are a classification model that is really good at following instructions. Please follow the user's instructions as precisely as possible."},]
                    },
                    {
                        "role": "user", 
                        "content": [{"type": "text", "text": prompt},]
                    },
                ]
            ]

            inputs = tokenizer.apply_chat_template(
                        conversation, 
                        tokenize=True, 
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                ).to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)

            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        elif model_path in {"meta-llama/Llama-2-7b-chat-hf", "meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"}:

            conversation = [
                {
                    "role": "system", 
                    "content": "You are a classification model that is really good at following instructions. Please follow the user's instructions as precisely as possible."
                },
                {
                    "role": "user", 
                    "content": prompt
                },
            ]
            
            inputs = tokenizer.apply_chat_template(
                        conversation, 
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                ).to(device)
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)

            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        elif model_path in {"Qwen/Qwen2.5-7B-Instruct"}:

            conversation = [
                {
                    "role": "system", 
                    "content": "You are a classification model that is really good at following instructions. Please follow the user's instructions as precisely as possible."
                },
                {
                    "role": "user", 
                    "content": prompt
                },
            ]

            text = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer([text], return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)
            
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)
            ]
            
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

            del generated_ids

        elif model_path in {"Qwen/Qwen3-8B"}:

            conversation = [
                {
                    "role": "system", 
                    "content": "You are a classification model that is really good at following instructions. Please follow the user's instructions as precisely as possible."
                },
                {
                    "role": "user", 
                    "content": prompt
                },
            ]

            text = tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )

            inputs = tokenizer(text, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)
            
            generated_ids = outputs[0][len(inputs.input_ids[0]):].tolist()
            
            response = tokenizer.decode(generated_ids, skip_special_tokens=True)

            del generated_ids

        elif model_path in {"mistralai/Mistral-7B-Instruct-v0.3"}:

            conversation = [
                {
                    "role": "system", 
                    "content": "You are a classification model that is really good at following instructions. Please follow the user's instructions as precisely as possible."
                },
                {
                    "role": "user", 
                    "content": prompt
                },
            ]

            inputs = tokenizer.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=32, use_cache=False)

            response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        with open("./results/fs_" + model_name + "_" + dataset_name + "_responses.csv", mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([index, response])


        del inputs
        del outputs
        torch.cuda.empty_cache()
        gc.collect()
    
    print("End of " + model_name + " fs evaluation")
