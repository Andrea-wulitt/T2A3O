import os
import torch
import json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))


def load_json(file_path):
    with open(file_path, "r", encoding='utf-8') as f:
        return json.load(f)

def device_dataset(data):
    train_num = int(len(data) * 0.6)
    train_data = data[: train_num]
    val_num = int(len(data) * 0.2)
    val_data = data[train_num: train_num + val_num]
    test_data = data[val_num + train_num:]
    return train_data, val_data, test_data

process_file_list = ['train_data', 'val_data', 'test_data']
origin_data_path = " "
new_data_path = " "
image_file_path = " "

C_datas = []
E_datas = []
for file in process_file_list:
   
    datas = load_json(f'{origin_data_path}/{file}.json')
    count = 0
    for line in tqdm(datas):
        img_name = line['images_name']
        if img_name[0] == 'C':
            C_datas.append(line)
        else:
            E_datas.append(line)

c_train, c_val, c_test = device_dataset(C_datas)
e_train, e_val, e_test = device_dataset(E_datas)

save_json(f'{new_data_path}/Chinese/train_data.json', c_train)
save_json(f'{new_data_path}/Chinese/val_data.json', c_val)
save_json(f'{new_data_path}/Chinese/test_data.json', c_test)
save_json(f'{new_data_path}/English/train_data.json', e_train)
save_json(f'{new_data_path}/English/val_data.json', e_val)
save_json(f'{new_data_path}/English/test_data.json', e_test)

print('finish!')