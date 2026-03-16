import os
import torch
import json
from tqdm import tqdm
from modelscope import AutoModelForCausalLM, AutoTokenizer

def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f: 
        return json.load(f)


def get_response(prompt, defin):
    messages = [
    {"role": "system", "content": defin}, 
    {"role": "user", "content": prompt}
    ]
    text = text_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = text_tokenizer([text], return_tensors="pt").to(text_model.device)

    generated_ids = text_model.generate(
        **model_inputs,
        max_new_tokens=512
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = text_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def order_type(order, line, Definition, Taskname):
    if order = "text":
        p = f'Text: "{line["text"]}";Please briefly analyze the meaning of the text by detecting {Definition}.'
    else:
        p = f'''{Definition}.Please consider which semantic anchors can be used to determine whether a meme is {Taskname} and output it in the following form:
        <Answer>{  } <\Answer >.'''
    return p

torch.set_grad_enabled(False)


text_model_name = " "
text_model = AutoModelForCausalLM.from_pretrained(
    text_model_name,
    torch_dtype="auto",
    device_map="auto"
)
text_tokenizer = AutoTokenizer.from_pretrained(text_model_name)


process_file_list = ['train_data', 'val_data', 'test_data']
origin_data_path = " "

new_data_path = " " 
image_file_path = "data"
for file in process_file_list:
    if os.path.exists(f'{new_data_path}/{file}.json'):
        datas = load_json(f'{new_data_path}/{file}.json')
    else:
        datas = load_json(f'{origin_data_path}/{file}.json')
    count = 0
    for line in tqdm(datas):
        if 'ed_text' in line:
            continue
        img_name = line['images_name']
        img = f'{image_file_path}/{img_name}'
        
        try:
            task = order_type(order, line, Definition, Taskname)
            task_text = get_response(task, defin)
            line['task_text'] = task_text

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