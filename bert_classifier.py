"""
Classify a sentence based on empathy level.
Thanks to this medium post: https://medium.com/@raoashish10/fine-tuning-a-pre-trained-bert-model-for-classification-using-native-pytorch-c5f33e87616e
"""


import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from torch import LongTensor
from torch.optim import AdamW
from pathlib import Path
import csv
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from dotenv import load_dotenv
import os
from transformers import AutoTokenizer, BertForSequenceClassification, BertConfig
import json


BATCH_SIZE = 32
NUM_EPOCHS = 15
LR = 1e-5


class DataPreparer:
	def __init__(self, train_pct: float, dev_pct: float, seed=42):
		assert train_pct + dev_pct < 1
		self.root_dir = Path('dataset')

		self.train_pct = train_pct
		self.dev_pct = dev_pct
		self.test_pct = 1 - train_pct - dev_pct

		self.examples = self.load_data_csv()
		self.train, others = train_test_split(self.examples, train_size=self.train_pct)
		self.dev, self.test = train_test_split(others, train_size=self.dev_pct / (1 - self.train_pct))

	
	def load_data_csv(self):
		examples = []
		
		er_path = self.root_dir / 'emotional-reactions-reddit.csv'
		ex_path = self.root_dir / 'explorations-reddit.csv'
		it_path = self.root_dir / 'interpretations-reddit.csv'

		# load up the examples first from er file
		with open(er_path, 'r') as erfile:
			reader = csv.reader(erfile)
			header = next(reader)
			
			for line in reader:
				examples.append({
					"seeker": line[2],
					"response": line[3],
					"level_er": line[4],
				})
		
		with open(ex_path, 'r') as exfile:
			reader = csv.reader(exfile)
			header = next(reader)
			reader = list(reader)

			for i in range(len(examples)):
				line = reader[i]
				examples[i]['level_ex'] = line[4]
		
		with open(it_path, 'r') as itfile:
			reader = csv.reader(itfile)
			header = next(reader)
			reader = list(reader)

			for i in range(len(examples)):
				line = reader[i]
				examples[i]['level_it'] = line[4]
		
		return examples
			


class EmpathyDataset(Dataset):
	def __init__(self, examples: list, empathy_type: str):
		match empathy_type:
			case 'er':
				self.empathy_type = 'er'
			case 'ex':
				self.empathy_type = 'ex'
			case 'it':
				self.empathy_type = 'it'
	
		self.raw_examples = examples
	
	def __len__(self):
		return len(self.raw_examples)
	
	def __getitem__(self, idx):
		match self.empathy_type:
			case 'er':
				example = self.raw_examples[idx].copy()
				example.pop('level_ex')
				example.pop('level_it')
				level = example.pop('level_er')
				example['level'] = int(level)
				return example
			case 'ex':
				example = self.raw_examples[idx].copy()
				example.pop('level_er')
				example.pop('level_it')
				level = example.pop('level_ex')
				example['level'] = int(level)
				return example
			case 'it':
				example = self.raw_examples[idx].copy()
				example.pop('level_er')
				example.pop('level_ex')
				level = example.pop('level_it')
				example['level'] = int(level)
				return example


class EmpathyDistinguisherDataset(Dataset):
	def __init__(self, examples: list):
		self.raw_examples = examples
	
	def __len__(self):
		return len(self.raw_examples)
	
	def __getitem__(self, idx):
		example = self.raw_examples[idx].copy()
		level_ex = int(example.pop('level_ex'))
		level_er = int(example.pop('level_er'))
		level_it = int(example.pop('level_it'))

		if level_ex == 0 and level_er == 0 and level_it == 0:
			example['level'] = 0  # no empathy
		elif level_ex > 0 and level_er == 0 and level_it == 0:
			example['level'] = 1  # explorations present
		elif level_ex == 0 and level_er > 0 and level_it == 0:
			example['level'] = 2  # reactions present
		elif level_ex == 0 and level_er == 0 and level_it > 0:
			example['level'] = 3  # interpretation present
		elif level_ex > 0 and level_er == 0 and level_it > 0:
			example['level'] = 4  # explorations and interpretations present
		elif level_ex > 0 and level_er > 0 and level_it == 0:
			example['level'] = 5  # explorations and reactions present
		elif level_ex == 0 and level_er > 0 and level_it > 0:
			example['level'] = 6  # reactions and interpretations present
		elif level_ex > 0 and level_er > 0 and level_it > 0:
			example['level'] = 7  # everything present
		
		return example


class FullSpectrumEmpathyDataset(Dataset):
	def __init__(self, examples: list):
		self.raw_examples = examples
	
	def __len__(self):
		return len(self.raw_examples)
	
	def __getitem__(self, idx):
		example = self.raw_examples[idx].copy()
		level_ex = int(example.pop('level_ex'))
		level_er = int(example.pop('level_er'))
		level_it = int(example.pop('level_it'))

		match (level_ex, level_er, level_it):
			case (0, 0, 0):
				example['level'] = 0
			case (1, 0, 0):
				example['level'] = 1
			case (2, 0, 0):
				example['level'] = 2
			case (0, 1, 0):
				example['level'] = 3
			case (0, 2, 0):
				example['level'] = 4
			case (0, 0, 1):
				example['level'] = 5
			case (0, 0, 2):
				example['level'] = 6
			case (1, 0, 1):
				example['level'] = 7
			case (2, 0, 2):
				example['level'] = 8
			case (1, 0, 2):
				example['level'] = 9
			case (2, 0, 1):
				example['level'] = 10
			case (1, 1, 0):
				example['level'] = 11
			case (2, 2, 0):
				example['level'] = 12
			case (1, 2, 0):
				example['level'] = 13
			case (2, 1, 0):
				example['level'] = 14
			case (0, 1, 1):
				example['level'] = 15
			case (0, 2, 2):
				example['level'] = 16
			case (0, 1, 2):
				example['level'] = 17
			case (0, 2, 1):
				example['level'] = 18
			case (1, 1, 1):
				example['level'] = 19
			case (2, 2, 2):
				example['level'] = 20
			case (2, 1, 1):
				example['level'] = 21
			case (1, 2, 1):
				example['level'] = 22
			case (1, 1, 2):
				example['level'] = 23


if __name__ == "__main__":
	load_dotenv()
	hf_token = os.environ["HF_TOKEN"]

	preparer = DataPreparer(0.8, 0.1)

	em_train_ds = EmpathyDataset(preparer.train, 'er')
	em_train_dl = DataLoader(em_train_ds, batch_size=BATCH_SIZE)
	em_dev_ds = EmpathyDataset(preparer.dev, 'er')
	em_dev_dl = DataLoader(em_dev_ds, batch_size=BATCH_SIZE)
	em_test_ds = EmpathyDataset(preparer.test, 'er')
	em_test_dl = DataLoader(em_test_ds, batch_size=BATCH_SIZE)

	ex_train_ds = EmpathyDataset(preparer.train, 'ex')
	ex_train_dl = DataLoader(ex_train_ds, batch_size=BATCH_SIZE)
	ex_dev_ds = EmpathyDataset(preparer.dev, 'ex')
	ex_dev_dl = DataLoader(ex_dev_ds, batch_size=BATCH_SIZE)
	ex_test_ds = EmpathyDataset(preparer.test, 'ex')
	ex_test_dl = DataLoader(ex_test_ds, batch_size=BATCH_SIZE)

	it_train_ds = EmpathyDataset(preparer.train, 'it')
	it_train_dl = DataLoader(it_train_ds, batch_size=BATCH_SIZE)
	it_dev_ds = EmpathyDataset(preparer.dev, 'it')
	it_dev_dl = DataLoader(it_dev_ds, batch_size=BATCH_SIZE)
	it_test_ds = EmpathyDataset(preparer.test, 'it')
	it_test_dl = DataLoader(it_test_ds, batch_size=BATCH_SIZE)

	dist_train_ds = EmpathyDistinguisherDataset(preparer.train)
	dist_train_dl = DataLoader(dist_train_ds, batch_size=BATCH_SIZE)
	dist_dev_ds = EmpathyDistinguisherDataset(preparer.dev)
	dist_dev_dl = DataLoader(dist_dev_ds, batch_size=BATCH_SIZE)
	dist_test_ds = EmpathyDistinguisherDataset(preparer.test)
	dist_test_dl = DataLoader(dist_test_ds, batch_size=BATCH_SIZE)

	fulls_train_ds = EmpathyDistinguisherDataset(preparer.train)
	fulls_train_dl = DataLoader(fulls_train_ds, batch_size=BATCH_SIZE)
	fulls_dev_ds = EmpathyDistinguisherDataset(preparer.dev)
	fulls_dev_dl = DataLoader(fulls_dev_ds, batch_size=BATCH_SIZE)
	fulls_test_ds = EmpathyDistinguisherDataset(preparer.test)
	fulls_test_dl = DataLoader(fulls_test_ds, batch_size=BATCH_SIZE)

	tokenizer = AutoTokenizer.from_pretrained('bert-base-cased', token=hf_token)
	config = BertConfig(
		hidden_size=192,
		num_hidden_layers=6,
		num_attention_heads=6,
		intermediate_size=768,
		num_labels=24
	)
	model = BertForSequenceClassification(config)
	# model = BertForSequenceClassification.from_pretrained('bert-base-cased', num_labels=3, token=hf_token)

	if not torch.cuda.is_available():
		print('Unable to use GPU!')
		device = 'cpu'
	else:
		device = 'cuda'
		model.to(device)

	optimizer = AdamW(model.parameters(), lr=LR)
	loss_fn = CrossEntropyLoss()

	task_train_dl = fulls_train_dl
	task_dev_dl = fulls_dev_dl
	task_test_dl = fulls_test_dl
	save_filename = 'fulls_test_results.json'

	for i, epoch in enumerate(range(1, NUM_EPOCHS + 1)):
		print('Start epoch', i+1)
		model.train()

		optimizer.zero_grad()

		total_loss = 0
		total_batches = 0
		for j, batch in enumerate(task_train_dl):
			levels = batch['level']
			batch = tokenizer(batch['response'], padding=True, truncation=True)
			output = model(input_ids=LongTensor(batch['input_ids']).to(device), attention_mask=LongTensor(batch['attention_mask']).to(device))
			
			pred = output.logits
			labels = LongTensor(levels).to(device)
			loss = loss_fn(pred, labels)
		
			loss.backward()
			optimizer.step()

			print(f'\tbatch loss: {loss.item()} ({j+1}/{len(task_train_dl)})')

			total_loss += loss.item()
			total_batches += 1

			torch.cuda.empty_cache()
		
		print(f"Epoch {i+1} average loss: {total_loss / total_batches}")

		model.eval()
		correct = 0
		n_total = 0
		total_loss = 0
		total_batches = 0
		for j, batch in enumerate(task_dev_dl):
			levels = batch['level']
			batch = tokenizer(batch['response'], padding=True, truncation=True)

			with torch.no_grad():
				output = model(input_ids=LongTensor(batch['input_ids']).to(device), attention_mask=LongTensor(batch['attention_mask']).to(device))
			
			pred = output.logits
			labels = LongTensor(levels).to(device)
			loss = loss_fn(pred, labels)

			print(f"\tdev batch loss: {loss.item()} ({j+1}/{len(task_dev_dl)})")
			total_loss += loss.item()
			total_batches += 1

			# correct += (pred.argmax(1) == labels).sum().item()
			# n_total += len(labels)
			for k in range(len(pred)):
				prediction = pred[k].argmax()
				true_label = labels[k]
				if prediction == true_label:
					correct += 1
				n_total += 1

			torch.cuda.empty_cache()
		
		print(f'Epoch {i+1} dev prediction accuracy:', correct / n_total)
		dev_f1 = f1_score(labels.cpu(), pred.argmax(1).cpu(), average='micro')
		print(f'Epoch {i+1} dev f1 score:', dev_f1)

	test_results = []
	correct = 0
	total = 0
	for j, batch in enumerate(task_test_dl):
		levels = batch['level']
		batch_tokens = tokenizer(batch['response'], padding=True, truncation=True)

		with torch.no_grad():
			output = model(input_ids=LongTensor(batch_tokens['input_ids']).to(device), attention_mask=LongTensor(batch_tokens['attention_mask']).to(device))
		
		pred = output.logits
		labels = LongTensor(levels).to(device)
		loss = loss_fn(pred, labels)
		print(f"\ttest batch loss: {loss.item()} ({j+1}/{len(task_test_dl)})")

		for k in range(len(pred)):
			prediction = pred[k].argmax()
			true_label = labels[k]
			response = batch['response'][k]
			test_results.append({
				'prediction': int(prediction),
				'true_label': int(true_label),
				'response': response
			})

			if prediction == true_label:
				correct += 1
			total += 1
	
	print(f'Final test accuracy:', correct / total)
	test_results.append({"Total accuracy": correct/total})
	test_f1 = f1_score(labels.cpu(), pred.argmax(1).cpu(), average='micro')
	print(f'Final test f1:', test_f1)
	test_results.append({"Total f1": test_f1})
	
	with open(save_filename, 'w') as jsonfile:
		json.dump(test_results, jsonfile)