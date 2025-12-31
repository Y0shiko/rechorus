# -*- coding: UTF-8 -*-

import os
import gc
import torch
import torch.nn as nn
import logging
import numpy as np
from time import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List

from utils import utils
from models.BaseModel import BaseModel


@staticmethod 
def eval_metrics(predictions, ground_truths, k_values):
		Recalls, MRRs = [], []
		# 将predictions转换为numpy数组以确保兼容性
		predictions = np.array(predictions)
		ground_truths = np.array(ground_truths)
		
		# 对预测结果进行排序，获取降序排列的索引
		sorted_indices = np.argsort(-predictions, axis=1)  # 使用负号来实现降序排列
		
		# 遍历每个k值
		for k in k_values:
			current_recall = 0
			current_mrr = 0.0

			# 获取top-k的索引
			top_k_indices = sorted_indices[:, :k]

			# 遍历每个样本
			for i in range(len(ground_truths)):
				# 检查真实标签是否在top-k预测中
				if ground_truths[i] in top_k_indices[i]:
					# 找到真实标签在top-k中的位置
					position = np.where(top_k_indices[i] == ground_truths[i])[0][0]
					# 计算召回率（找到即为1）
					current_recall += 1
					# 计算MRR（倒数排名）
					current_mrr += 1.0 / (position + 1)  # 位置从0开始，所以+1
			
			Recalls.append(current_recall / len(ground_truths))
			MRRs.append(current_mrr / len(ground_truths))

		return Recalls, MRRs
def load_batches(batch, padding_num):
    user, sequence, position, length, target = [], [], [], [], []
    # Determine the maximum sequence length
    max_length = max([data_index[2] for data_index in batch])

    for data_index in batch:
        # Extract user ID, sequence, positions, length, and target item from the data index
        user.append(data_index[0][0])
        sequence.append(data_index[0][1:] + [padding_num] * (max_length - data_index[2]))
        position.append(data_index[1][0:] + [padding_num] * (max_length - data_index[2]))
        length.append(data_index[2])
        target.append(data_index[3])

    return np.array(user), np.array(sequence), np.array(position), np.array(length).reshape(-1, 1), np.array(target)

def generate_batches(input_data, batch_size, padding_num, is_train):
    user_all, sequence_all, position_all, length_all, target_all = [], [], [], [], []
    # Calculate the number of batches
    num_batches = int(len(input_data) / batch_size)

    if is_train:
        # Shuffle the input data if it is for training
        np.random.shuffle(input_data)

    for batch_index in range(num_batches):
        start_index = batch_index * batch_size
        batch = input_data[start_index:start_index + batch_size]
        user, sequence, position, length, target = load_batches(batch, padding_num)
        user_all.append(user)
        sequence_all.append(sequence)
        position_all.append(position)
        length_all.append(length)
        target_all.append(target)
    

    return user_all, sequence_all, position_all, length_all, target_all, num_batches

class LightGC2NRunner(object):
	@staticmethod
	def parse_runner_args(parser):
		parser.add_argument('--epoch', type=int, default=200,
							help='Number of epochs.')
		parser.add_argument('--check_epoch', type=int, default=1,
							help='Check some tensors every check_epoch.')
		parser.add_argument('--test_epoch', type=int, default=-1,
							help='Print test results every test_epoch (-1 means no print).')
		parser.add_argument('--early_stop', type=int, default=10,
							help='The number of epochs when dev results drop continuously.')
		parser.add_argument('--lr', type=float, default=0.005,
							help='Learning rate.')
		parser.add_argument('--l2', type=float, default=0,
							help='Weight decay in optimizer.')
		parser.add_argument('--batch_size', type=int, default=256,
							help='Batch size during training.')
		parser.add_argument('--eval_batch_size', type=int, default=256,
							help='Batch size during testing.')
		parser.add_argument('--optimizer', type=str, default='Adam',
							help='optimizer: SGD, Adam, Adagrad, Adadelta')
		parser.add_argument('--num_workers', type=int, default=5,
							help='Number of processors when prepare batches in DataLoader')
		parser.add_argument('--pin_memory', type=int, default=0,
							help='pin_memory in DataLoader')
		parser.add_argument('--topk', type=str, default='5,10,20,50',
							help='The number of items recommended to each user.')
		parser.add_argument('--metric', type=str, default='NDCG,HR',
							help='metrics: NDCG, HR')
		parser.add_argument('--main_metric', type=str, default='',
							help='Main metric to determine the best model.')
		return parser

	def __init__(self, args):
		self.batch_size = args.batch_size
		self.train_models = args.train
		self.epoch = args.epoch
		self.check_epoch = args.check_epoch
		self.test_epoch = args.test_epoch
		self.early_stop = args.early_stop
		self.learning_rate = args.lr
		self.batch_size = args.batch_size
		self.eval_batch_size = args.eval_batch_size
		self.l2 = args.l2
		self.lr = args.lr
		self.optimizer_name = args.optimizer
		self.num_workers = args.num_workers
		self.pin_memory = args.pin_memory
		self.topk = [int(x) for x in args.topk.split(',')]
		self.metrics = [m.strip().upper() for m in args.metric.split(',')]
		self.main_metric = '{}@{}'.format(self.metrics[0], self.topk[0]) if not len(args.main_metric) else args.main_metric # early stop based on main_metric
		self.main_topk = int(self.main_metric.split("@")[1]) if "@" in self.main_metric else 0
		self.time = None  # will store [start_time, last_step_time]

		self.log_path = os.path.dirname(args.log_file) # path to save predictions
		self.save_appendix = args.log_file.split("/")[-1].split(".")[0] # appendix for prediction saving
		
	def train(self, data_dict: Dict[str, BaseModel.Dataset]):
		module = data_dict['train'].model
		train_data = data_dict['train'].corpus.train_data
		n_items = data_dict['train'].corpus.n_items
		batches_train = generate_batches(input_data=train_data, batch_size=self.batch_size, padding_num=n_items-1,
                                     is_train=True)
		if not isinstance(batches_train, (list, tuple)) or len(batches_train) != 6:
			raise ValueError("batches_train should be a list or tuple with 6 elements.")
		
		users, sequences, positions, lengths, targets, batch_num = batches_train
		for epoch in range(self.epoch):
			time_start = time()
			shuffled_indices = np.random.permutation(batch_num)
			total_loss = 0
			for index in shuffled_indices:
				user = users[index]
				sequence = sequences[index]
				position = positions[index]
				length = lengths[index]
				target = targets[index]
				batch_loss, _ = module.model_training(
                    user=user, 
                    sequence=sequence, 
                    position=position, 
                    length=length,
                    target=target, 
                    learning_rate=self.lr, 
                    dropout_rate=module.dropout_rate
                )
				total_loss += batch_loss
			avg_loss = total_loss / batch_num
			time_consumption = time() - time_start
			print(
            'Epoch {} - Training Loss: {:.5f} - Training time: {:.3}'.format(epoch, avg_loss, time_consumption))
		
	
	def evaluate(self, dataset: BaseModel.Dataset, topks: list, metrics: list) -> Dict[str, float]:
		"""
		Evaluate the results for an input dataset.
		:return: result dict (key: metric@k)
		"""
		module = dataset.model
		test_data = dataset.corpus.test_data
		n_items = dataset.corpus.n_items
		batches_test = generate_batches(input_data=test_data, batch_size=self.batch_size, padding_num=n_items-1,
                                     is_train=True)
		user_all, sequence_all, position_all, length_all, target_all, test_batch_num = (
        batches_test[0], batches_test[1], batches_test[2],
        batches_test[3], batches_test[4], batches_test[5])
		for batch_index in range(test_batch_num):
			test_target = target_all[batch_index]
		rc_5, rc_10, rc_20, mrr_5, mrr_10, mrr_20 = 0, 0, 0, 0, 0, 0
		predictions = self.predict(dataset)
		recall, mrr = eval_metrics(predictions, test_target, [5, 10, 20])
		rc_5 += recall[0]
		rc_10 += recall[1]
		rc_20 += recall[2]
		mrr_5 += mrr[0]
		mrr_10 += mrr[1]
		mrr_20 += mrr[2]
		eval_length = len(dataset.corpus.test_data)
		eval = [rc_5 / eval_length, rc_10 / eval_length, rc_20 / eval_length, mrr_5 / eval_length, mrr_10 / eval_length,
				mrr_20 / eval_length]
		return eval
	def print_res(self, dataset: BaseModel.Dataset) -> str:
		"""
		Construct the final result string before/after training
		:return: test result string
		"""
		result = self.evaluate(dataset, self.topk, self.metrics)
		res_str = '(rc_5: '+str(result[0])+', rc_10: '+str(result[1])+', rc_20: '+str(result[2])+', mrr_5: '+str(result[3])+', mrr_10: '+str(result[4])+', mrr_20: '+str(result[5])+')'
		return res_str
		
        # return res_str
	def predict(self, dataset: BaseModel.Dataset, save_prediction: bool = False) -> np.ndarray:
		"""
		The returned prediction is a 2D-array, each row corresponds to all the candidates,
		and the ground-truth item poses the first.
		Example: ground-truth items: [1, 2], 2 negative items for each instance: [[3,4], [5,6]]
				 predictions like: [[1,3,4], [2,5,6]]
		"""
		module = dataset.model
		test_data = dataset.corpus.test_data
		n_items = dataset.corpus.n_items
		batches_test = generate_batches(input_data=test_data, batch_size=self.batch_size, padding_num=n_items-1,
                                     is_train=True)
		user_all, sequence_all, position_all, length_all, target_all, test_batch_num = (
        batches_test[0], batches_test[1], batches_test[2],
        batches_test[3], batches_test[4], batches_test[5])
		for batch_index in range(test_batch_num):
			test_user = user_all[batch_index]
			test_sequence = sequence_all[batch_index]
			test_position = position_all[batch_index]
			test_length = length_all[batch_index]
			test_target = target_all[batch_index]
			# 使用重构后的评估方法，不需要sess参数
			prediction = module.model_evaluation(
				user=test_user, 
				sequence=test_sequence, 
				position=test_position,
				length=test_length, 
				target=test_target, 
				learning_rate=self.lr,
				dropout_rate=0
			)
		return prediction