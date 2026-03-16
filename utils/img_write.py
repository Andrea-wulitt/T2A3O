
import os
import torch
import json
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f: 
        return json.load(f)

torch.set_grad_enabled(False)

model_name = ' '
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).cuda().eval()
model.tokenizer = tokenizer

process_file_list = ['train_data', 'val_data', 'test_data']
origin_data_path = " "


new_data_path = " " 

image_file_path = " "


for file in process_file_list:
    
    if os.path.exists(f'{new_data_path}/{file}.json'):
        datas = load_json(f'{new_data_path}/{file}.json')
    else:
        datas = load_json(f'{origin_data_path}/{file}.json')
    count = 0
    for line in tqdm(datas):
        if 'od_mm' in line:
            continue
        img_name = line['images_name']
        img = f'{image_file_path}/{img_name}'
        
        try:
            Question = f'Text: "{line["text"]}";Please briefly analyze the meaning of the image-text pair by detecting {strategy}.'
            inputs = {'text': Question, 'image': img}
            response = model.generate(**inputs)
            line['task_img'] = response
          
        except (OSError, IOError) as e:
            print(f'Error loading image: {img_name}. The image file may be truncated or corrupted.')
            continue

        count += 1
        
        if count == 100:
          
            print('save_a_part')
            count = 0
            save_json(f'{new_data_path}/{file}.json', datas)

    save_json(f'{new_data_path}/{file}.json', datas)

print('finish!')