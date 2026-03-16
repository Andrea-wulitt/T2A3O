import logging
import torch
from torch import nn as nn
import torch.nn.functional as F
import json
from sklearn import metrics
from PIL import Image, ImageFile
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import AutoTokenizer, AdamW, get_linear_schedule_with_warmup
from transformers import ViTFeatureExtractor, ViTModel, XLMRobertaModel


import time
import random
import numpy as np
import os
import datetime
from tqdm import tqdm
import re

train_data = " "   
val_data = " "  
test_data = " "

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)


class VitBert(nn.Module):
    def __init__(self, vit, bert, num_labels):
        super(VitBert, self).__init__()
        self.vit = vit
        self.bert = bert
        self.num_labels = num_labels
        config = vit.config
        self.dropout = nn.Dropout(0.1)
        self.logit = nn.Parameter(torch.tensor(rt))
        self.logit1 = nn.Parameter(torch.tensor(rs))
        self.ReLU = nn.ReLU()
        self.classifier = nn.Linear(config.hidden_size * 5, self.num_labels)
        self.classifier1 = nn.Linear(config.hidden_size * 2, self.num_labels)
        self.bert.config.type_vocab_size = 4
        self.bert.embeddings.token_type_embeddings = nn.Embedding(
            self.bert.config.type_vocab_size, config.hidden_size
        )
        self.bert._init_weights(bert.embeddings.token_type_embeddings)

    def SLERP(self, image_embedding, text_embedding):
        alpha = self.logit.sigmoid()
        image_embedding_normed = image_embedding / image_embedding.norm(dim=1, keepdim=True)
        text_embedding_normed = text_embedding / text_embedding.norm(dim=1, keepdim=True)
        cos_sim = torch.nn.functional.cosine_similarity(image_embedding_normed, text_embedding_normed, dim=1).unsqueeze(1)
        omega = torch.arccos(cos_sim) + 1e-6  
        fused_embedding = torch.sin((1 - alpha) * omega) * image_embedding_normed + torch.sin(alpha * omega) * text_embedding_normed
        fused_embedding = fused_embedding / torch.sin(omega)

        return fused_embedding

    def forward(self, text, ta, vilt_img, tyi, t1, ta1, tyi1):
        text_hidden_states = self.bert(input_ids=text, attention_mask=ta, token_type_ids=tyi)[0]
        text_hidden_states1 = self.bert(input_ids=t1, attention_mask=ta1, token_type_ids=tyi1)[0]
        outputs = self.vit(pixel_values=vilt_img,)
        hidden_states, pool_output = outputs[0], outputs[1]

        hidden_states_mean = torch.sum(text_hidden_states * ta[:, :, None], dim=1) / torch.sum(ta, dim=1)[:, None]
        hidden_states_mean1 = torch.sum(text_hidden_states1 * ta1[:, :, None], dim=1) / torch.sum(ta1, dim=1)[:, None]
        m_aug = self.ReLU(self.SLERP(pool_output, hidden_states_mean) * self.logit1)
        m_aug1 = self.ReLU(self.SLERP(hidden_states_mean, hidden_states_mean1) * self.logit1) 
        mix_fitures = torch.cat([pool_output, m_aug, hidden_states_mean, m_aug1, hidden_states_mean1], dim=-1)
        
        logits = self.classifier(mix_fitures)

        return logits 


class Collator(object):
    def __init__(self, tokenizer, processor):
        self.tokenizer = tokenizer
        self.processor = processor

    def __call__(self, batch):
        max_text_length = max([len(line[0]) for line in batch])
        max_text_length1 = max([len(line[5]) for line in batch])
        max_text_length = max(max_text_length, max_text_length1)
        input_ids, attention_mask, token_type_ids = [], [], []
        input_ids1, attention_mask1, token_type_ids1 = [], [], []
        for line in batch:
          
            inputs, attention = line[0], line[1]
            token_type_id = line[4]
            inputs1, attention1 = line[5], line[6]
            token_type_id1 = line[7]
            input_ids.append(inputs + [self.tokenizer.pad_token_id] * (max_text_length - len(inputs)))
            attention_mask.append(attention + [0] * (max_text_length - len(attention)))
            token_type_ids.append(token_type_id + [0] * (max_text_length - len(token_type_id)))

            input_ids1.append(inputs1 + [self.tokenizer.pad_token_id] * (max_text_length - len(inputs1)))
            attention_mask1.append(attention1 + [0] * (max_text_length - len(attention1)))
            token_type_ids1.append(token_type_id1 + [0] * (max_text_length - len(token_type_id1)))

        pixel_value = torch.stack([line[2] for line in batch]).squeeze(1)
        lables1 = torch.tensor([line[3] for line in batch])
        sa_label, od_label, id_label = torch.tensor([line[8] for line in batch]), torch.tensor([line[9] for line in batch]), torch.tensor([line[10] for line in batch])
        outputs = {
            'input_ids': torch.tensor(input_ids),
            'attention_mask': torch.tensor(attention_mask),
            'pixel_value': pixel_value,
            'lables1': lables1,
            'token_type_ids': torch.tensor(token_type_ids),
            'input_ids1': torch.tensor(input_ids1),
            'attention_mask1': torch.tensor(attention_mask1),
            'token_type_ids1': torch.tensor(token_type_ids1),
            'sa_label': sa_label,
            'od_label': od_label,
            'id_label': id_label,
        }
        return outputs


class VitXLMRDataset(torch.utils.data.Dataset):
    def __init__(self, path, processor, tokenizer, usage="train"):
        self.path = path
        self.datas = load_json(path)
        self.processor = processor
        self.tokenizer = tokenizer
        self.usage = usage

    def __len__(self):
        return len(self.datas)

    def convert_str_to_ids(self, discription, token_type_id, head_space=True, max_id_num=100):
        inputs = []
        for i, token in enumerate(discription.split()):
            token = token if i == 0 and not head_space else ' ' + token
            tokenized_token = self.tokenizer(token, add_special_tokens=False)
            inputs += tokenized_token['input_ids']

        inputs = inputs[: max_id_num] if len(inputs) > max_id_num else inputs
        type_ids = [token_type_id] * len(inputs)
        return inputs, type_ids

    def __getitem__(self, idx):
        line = self.datas[idx]
        
        img, text, lable, lable2 = line['images_name'], line['text'], int(line['metaphor occurrence']), line['metaphor category']

        try:
            sa_label = int(line['sentiment category'][0])-1
        except (ValueError) as e:
            sa_label = 0
            print("invalid literal for int() with base 10: :",line)
        try:
            od_label = int(line['offensiveness detection'][0])
        except (ValueError) as e:
            od_label = 0
            print("invalid literal for int() with base 10: :",line)
        try:
            id_label = int(line['intention detection'][0])-1
        except (ValueError) as e:
            id_label = 0
            print("invalid literal for int() with base 10: :",line)

        md_minfo = line['md_mm']
        id_minfo = line['id_mm']
        ed_minfo = line['ed_mm']
        od_minfo = line['od_mm']

        md_minfo = line['md_text'] + " " + md_minfo if md_minfo.strip() != '' else line['md_text']
        id_minfo = line['id_text'] + " " + id_minfo if id_minfo.strip() != '' else line['id_text']
        ed_minfo = line['ed_text'] + " " + ed_minfo if ed_minfo.strip() != '' else line['ed_text']
        od_minfo = line['od_text'] + " " + od_minfo if od_minfo.strip() != '' else line['od_text']
        
        img = Image.open(f'{image_file_path}/{img}')
        if img.mode != 'RGB':
            img = img.convert("RGB")
        img_encoding = self.processor(img, padding="max_length", truncation=True, return_tensors='pt')
        img.close()
       
        md_inputs, md_type_ids = self.convert_str_to_ids(md_minfo, 1, max_id_num=100)
        ed_inputs, ed_type_ids = self.convert_str_to_ids(ed_minfo, 2, max_id_num=100)
        id_inputs, id_type_ids = self.convert_str_to_ids(id_minfo, 1, max_id_num=100)
        od_inputs, od_type_ids = self.convert_str_to_ids(od_minfo, 2, max_id_num=100)
        
        
        discription_inputs = [self.tokenizer.cls_token_id] + md_inputs + ed_inputs + [self.tokenizer.sep_token_id]
        discription_attention = [1] * len(discription_inputs)
        discription_type_ids = [0] + md_type_ids + ed_type_ids + [0]

        di = [self.tokenizer.cls_token_id] + id_inputs + od_inputs + [self.tokenizer.sep_token_id]
        da = [1] * len(di)
        dti = [0] + id_type_ids + od_type_ids + [0]

        if 1 not in discription_type_ids or 2 not in discription_type_ids:
            print(discription_type_ids)

        if lable2 == '' or 'complementary' in lable2:
            img_lable = 0
            text_lable = 0
        elif 'text' in lable2:
            img_lable = 0
            text_lable = 1
        elif 'image' in lable2:
            img_lable = 1
            text_lable = 0
        else:
            raise KeyError

        return discription_inputs, discription_attention, img_encoding['pixel_values'], lable, discription_type_ids, di, da, dti, sa_label, od_label, id_label

def format_time(elapsed):
    '''
    Takes a time in seconds and returns a string hh:mm:ss
    '''
    elapsed_rounded = int(round((elapsed)))

    return str(datetime.timedelta(seconds=elapsed_rounded))


def num_correct(preds, labels):
    preds = np.array(preds)
    labels = np.array(labels)
    return np.sum(preds == labels)


def save_json(file_name, data):
    with open(file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(data))


def load_json(file_path):
    with open(file_path, "r") as f:
        return json.load(f)


def save_best_ACC(f1_log):
    if not os.path.exists('acc_log'):
        os.makedirs('acc_log')

    with open(f'acc_log/{log_file_name}.txt', 'a' if os.path.exists(f'acc_log/{log_file_name}.txt') else 'w') as f:
        json.dump(f1_log, f)
        f.write('\n')


def save_best_F1(f1_log):
    if not os.path.exists('f1_log'):
        os.makedirs('f1_log')

    with open(f'f1_log/{log_file_name}.txt', 'a' if os.path.exists(f'f1_log/{log_file_name}.txt') else 'w') as f:
        json.dump(f1_log, f)
        f.write('\n')


if not os.path.exists('log'):
    os.makedirs('log')
file_handler = logging.FileHandler(f'log/{log_file_name}.txt')
file_handler.setLevel(level=logging.INFO)
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

logger.info(f"device:{device}")

tokenizer = AutoTokenizer.from_pretrained(language_model)
processor = ViTFeatureExtractor.from_pretrained(vision_model)


def train():
    bert = XLMRobertaModel.from_pretrained(language_model)
    vit = ViTModel.from_pretrained(vision_model)
    task_num_label = task_classes_num[task_class]
    model = VitBert(vit, bert, task_num_label)
    train_dataset = VitXLMRDataset(train_data, processor, tokenizer, usage="train")
    val_dataset = VitXLMRDataset(val_data, processor, tokenizer, usage="val")
    test_dataset = VitXLMRDataset(test_data, processor, tokenizer, usage="test")
   

    logger.info('{:>5,} training samples'.format(len(train_dataset)))
    logger.info('{:>5,} validation samples'.format(len(val_dataset)))
    logger.info('{:>5,} test samples'.format(len(test_dataset)))
    best_val_f1_score = {'f1': -1,
                         'acc': -1,
                         'recall': -1,
                         'precision': -1}

    train_dataloader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor)
    )

    validation_dataloader = DataLoader(
        val_dataset,
        sampler=SequentialSampler(val_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor)
    )

    test_dataloader = DataLoader(
        test_dataset,
        sampler=SequentialSampler(test_dataset),
        batch_size=BATCH_SIZE,
        collate_fn=Collator(tokenizer, processor)
    )
    
    model.to(device)

    optimizer = AdamW(model.parameters(),
                      lr=LR,
                      eps=1e-8
                      )

    total_steps = len(train_dataloader) * EPOCHES

    scheduler = get_linear_schedule_with_warmup(optimizer,
                                                num_warmup_steps=0,
                                                num_training_steps=total_steps)

    loss_func = torch.nn.CrossEntropyLoss()
    contrastive_criterion = ConLoss(temperature=0.5)

    total_t0 = time.time()
    best_count = 0
    if do_train:
        for epoch_i in range(0, EPOCHES):
            logger.info("")
            logger.info('======== Epoch {:} / {:} ========'.format(epoch_i + 1, EPOCHES))
            logger.info('Training...')

            t0 = time.time()

            total_train_loss = 0

            model.train()

            for batch in tqdm(train_dataloader, desc="Training"):
                if task_class == 0:
                    labels = batch['sa_label'].to(device)
                elif task_class == 1:
                    labels = batch['id_label'].to(device)
                elif task_class == 2:
                    labels = batch['od_label'].to(device)
                else:
                    labels = batch['lables1'].to(device)

                text = batch['input_ids'].to(device)
                text_attention = batch['attention_mask'].to(device)
                image = batch['pixel_value'].to(device)
                token_type_ids = batch['token_type_ids'].to(device)  
                text1 = batch['input_ids1'].to(device)
                text_attention1 = batch['attention_mask1'].to(device)
                token_type_ids1 = batch['token_type_ids1'].to(device)  
                
                model.zero_grad()
                logits = model(text, text_attention, image, token_type_ids, text1, text_attention1, token_type_ids1) 

                mix_loss = loss_func(logits, labels.long())

                total_loss = mix_loss  

                total_train_loss += total_loss.item()
                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

                scheduler.step()

            avg_train_loss = total_train_loss / len(train_dataloader)

            training_time = format_time(time.time() - t0)

            logger.info("")
            logger.info("  Average training loss1: {0:.2f}".format(avg_train_loss))
            logger.info("  Training epcoh took: {:}".format(training_time))

            val_f1_score = evaluation(model, validation_dataloader, epoch_i)
            if best_val_f1_score['acc'] < val_f1_score['acc']:
                best_val_f1_score = val_f1_score
                torch.save(model.state_dict(), trained_model_path)
                best_count = 0
            else:
                best_count += 1
                if best_count > 20:
                    logger.info("Early Stop!")
                    break

    model.load_state_dict(torch.load(trained_model_path))
    best_test_f1_score = evaluation(model, test_dataloader, 0, val=False, save=True)


    f1_log = {
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'Epoch': EPOCHES,
        'LR': LR,
        'MAX_LEN': MAX_LEN,
        'F1_best_val': best_val_f1_score,
        'F1_best_test': best_test_f1_score,
        
    }
    save_best_F1(f1_log)
    logger.info("")
    logger.info("Training complete!")
    for key in f1_log:
        logger.info(f'{key}: {f1_log[key]}')
    logger.info("Total training took {:} (h:mm:ss)".format(format_time(time.time() - total_t0)))
    return f1_log


def evaluation(model, dataloader, epoch, val=True, save=False):
    logger.info("")
    logger.info("Running Validation..." if val else "Running Test...")

    t0 = time.time()

    model.eval()

    total_pred = np.array([], dtype=int)
    total_gold = np.array([], dtype=int)

    s_total_pred = np.array([], dtype=int)
    s_total_gold = np.array([], dtype=int)

    for batch in tqdm(dataloader, desc="Evaluating" if val else "Testing"):

        if task_class == 0:
            labels = batch['sa_label'].to(device)
        elif task_class == 1:
            labels = batch['id_label'].to(device)
        elif task_class == 2:
            labels = batch['od_label'].to(device)
        else:
            labels = batch['lables1'].to(device)

        text = batch['input_ids'].to(device)
        text_attention = batch['attention_mask'].to(device)
        image = batch['pixel_value'].to(device)
        text1 = batch['input_ids1'].to(device)
        text_attention1 = batch['attention_mask1'].to(device)
        token_type_ids1 = batch['token_type_ids1'].to(device)  

        token_type_ids = batch['token_type_ids'].to(device)

        with torch.no_grad():
            logits = model(text, text_attention, image, token_type_ids, text1, text_attention1, token_type_ids1)
            predict = torch.argmax(logits.cpu().detach(), dim=-1)

            total_gold = np.append(total_gold, labels.cpu())
            total_pred = np.append(total_pred, predict)

     

    acc = round(metrics.accuracy_score(total_gold, total_pred) * 100, 2)
    report = metrics.classification_report(total_gold, total_pred, digits=4)
    confusion = metrics.confusion_matrix(total_gold, total_pred).tolist()
    macro_f1 = round(metrics.f1_score(total_gold, total_pred, average='macro', zero_division=0) * 100, 2) 
    weighted_f1 = round(metrics.f1_score(total_gold, total_pred, average='weighted', zero_division=0) * 100, 2)
    recall = round(metrics.recall_score(total_gold, total_pred, average='weighted', zero_division=0) * 100, 2)
    precision = round(metrics.precision_score(total_gold, total_pred, average='weighted', zero_division=0) * 100, 2)
    f1 = macro_f1 if val else weighted_f1

    record = {
        'epoch': epoch + 1,
        'f1': f1,
        'recall': recall,
        'precision': precision,
        'acc': acc,
        'report': report,
        'confusion': confusion,

    }
    logger.info("")
    for key in sorted(record.keys()):
        logger.info(f"  {key} = {str(record[key])}")
    logger.info("")

    if save:
        saved_list = [[int(i), int(j)] for i, j in zip(total_pred, total_gold)]
        save_json('VitXLMR_argument2_test_result.json', saved_list)

    validation_time = format_time(time.time() - t0)

    logger.info("  Validation took: {:}".format(validation_time))

    return record


f1_list, recall_list, precision_list, acc_list = [], [], [], []
times = 5
logger.info(f'begin')
for _ in range(times):
    f1_log = train()
    f1_list.append(f1_log['F1_best_test']['f1'])
    recall_list.append(f1_log['F1_best_test']['recall'])
    precision_list.append(f1_log['F1_best_test']['precision'])
    acc_list.append(f1_log['F1_best_test']['acc'])

logger.info(f'Average F1/Recall/Precision/ACC: {round(sum(f1_list) / times, 2)}/{round(sum(recall_list) / times, 2)}/{round(sum(precision_list) / times, 2)}/{round(sum(acc_list) / times, 2)}')

logger.info(f'end')

