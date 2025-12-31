# -*- coding: UTF-8 -*-

import os
import pickle
import argparse
import logging
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from utils import utils

def matrix2list(matrix):
    df = pd.DataFrame(matrix, columns=['row', 'column'])
    unique_df = df.drop_duplicates()
    return unique_df.values.tolist()


def trans_matrix_form(data):
    """
    Transform input data into matrix form.
    This function processes a list of records, where each record contains a user sequence,
    and constructs four matrices that represent sequential and interactive relationships
    between users and items.
    """
    matrix_i2i, matrix_i2u, matrix_u2i, matrix_u2u = [], [], [], []

    for record in data:
        sequence = record[0]
        user = int(sequence[0])  # Extract the user ID from the sequence
        items = [int(i) for i in sequence[1:]]  # Extract the interacted item IDs

        # Construct the sequential relations of items within a user's sequence
        for item_index in range(len(items) - 1):
            item_temp = items[item_index]
            next_item = items[item_index + 1]
            matrix_i2i.append([item_temp, item_temp])  # Self-relation of items
            matrix_i2i.append([item_temp, next_item])  # Relation from one item to the next

        # Construct the interactive relations between the user and all items
        for item in items:
            matrix_u2i.append([user, item])  # User-item interaction
            matrix_i2u.append([item, user])  # Item-user interaction

        # User's self-relation
        matrix_u2u.append([user, user])

    # Convert the lists of tuples into NumPy arrays
    matrix_i2i = np.array(matrix2list(matrix_i2i))
    matrix_i2u = np.array(matrix2list(matrix_i2u))
    matrix_u2i = np.array(matrix2list(matrix_u2i))
    matrix_u2u = np.array(matrix2list(matrix_u2u))

    return [matrix_i2i, matrix_i2u, matrix_u2i, matrix_u2u]


def matrix2inverse(array_in, row_index, col_index, matrix_dimension):
    # Extract the rows and columns from the input matrix, adjusting for the given index offsets
    matrix_rows = [row + row_index for row, _ in array_in]
    matrix_columns = [col + col_index for _, col in array_in]

    # Initialize a list to hold the values for the inverse matrix, all set to 1
    matrix_value = [1.] * len(matrix_rows)

    # Create the sparse matrix using the Scipy COO format, which is efficient for large matrices
    inverse_matrix = coo_matrix((matrix_value, (matrix_rows, matrix_columns)),
                                shape=(matrix_dimension, matrix_dimension))
    return inverse_matrix


def graph_construction(matrices, n_items, n_users):
    """
    Construct a graph from matrices.
    This function takes in a list of matrices representing various relationships
    and constructs a graph by inverting the matrices to create adjacency matrices.
    It then converts these matrices into a sparse format for efficient memory usage.
    """
    graph_matrices = []  # Initialize a list to store the constructed graph matrices
    item_size = n_items # Get the number of unique items
    user_size = n_users  # Get the number of unique users
    num_all = item_size + user_size  # Calculate the total number of entities

    # Create the inverse matrices for the given relationships
    matrix_i2i = matrix2inverse(matrices[0], row_index=0, col_index=0, matrix_dimension=num_all)
    matrix_i2u = matrix2inverse(matrices[1], row_index=0, col_index=item_size, matrix_dimension=num_all)
    matrix_u2i = matrix2inverse(matrices[2], row_index=item_size, col_index=0, matrix_dimension=num_all)
    matrix_u2u = matrix2inverse(matrices[3], row_index=item_size, col_index=item_size, matrix_dimension=num_all)

    # Append the inverse matrices to the graph matrices list
    graph_matrices.append(matrix_i2i)
    graph_matrices.append(matrix_i2u)
    graph_matrices.append(matrix_u2i)
    graph_matrices.append(matrix_u2u)

    # Convert the graph matrices into a sparse matrix format (COO)
    laplace_list = [adj.tocoo() for adj in graph_matrices]

    # Sum all the sparse matrices to create the overall graph Laplacian matrix
    return sum(laplace_list)


class LightGC2NReader(object):
    @staticmethod
    def parse_data_args(parser):
        parser.add_argument('--path', type=str, default='data/',
                            help='Input data dir.')
        parser.add_argument('--dataset', type=str, default='Grocery_and_Gourmet_Food',
                            help='Choose a dataset.')
        parser.add_argument('--sep', type=str, default='\t',
                            help='sep of csv file.')
        return parser

    def __init__(self, args):
        self.sep = args.sep
        self.prefix = args.path
        self.dataset = args.dataset
        self._read_data()
        input_matrices = trans_matrix_form(self.train_data)
        self.laplace_list = graph_construction(input_matrices, self.n_items, self.n_users) 

    def _read_data(self):
        logging.info('Reading data from \"{}\", dataset = \"{}\" '.format(self.prefix, self.dataset))
        self.data_df_ = dict()
        
        for key in ['train', 'dev', 'test']:
            self.data_df_[key] = pd.read_csv(os.path.join(self.prefix, self.dataset, key + '.csv'), sep=self.sep).reset_index(drop=True).sort_values(by = ['user_id','time'])
            self.data_df_[key] = utils.eval_list_columns(self.data_df_[key])
        key_columns = ['user_id','item_id','time']
        
        data_ = {}  # 使用空字典而不是有问题的结构
    
        for idx, line in self.data_df_['train'].iterrows():
            user_id = line['user_id']  # 假设DataFrame有user_id列
            item_id = line['item_id']  # 假设DataFrame有item_id列
            
            # 如果用户ID不在字典中，初始化
            if user_id not in data_:
                data_[user_id] = [[], [],[], 0, 0,0]  # [物品列表, 目标物品ID]
            
            # 更新用户的数据
            data_[user_id][0].append(item_id)  # 添加物品到列表
            data_[user_id][3] = item_id       # 更新目标物品ID（通常是最后一个）

        for idx, line in self.data_df_['dev'].iterrows():
            user_id = line['user_id']  # 假设DataFrame有user_id列
            item_id = line['item_id']  # 假设DataFrame有item_id列
            
            # 如果用户ID不在字典中，初始化
            if user_id not in data_:
                data_[user_id] = [[0],[0], [0], 0, 0, 0]  # [物品列表, 目标物品ID]
            data_[user_id][1] = data_[user_id][0]
            data_[user_id][1].append(item_id)
            # 更新用户的数据 
            data_[user_id][4] = item_id 

        for idx, line in self.data_df_['test'].iterrows():
            user_id = line['user_id']  # 假设DataFrame有user_id列
            item_id = line['item_id']  # 假设DataFrame有item_id列
            
            # 如果用户ID不在字典中，初始化
            if user_id not in data_:
                data_[user_id] = [[0],[0], [0], 0, 0, 0]  # [物品列表, 目标物品ID]
            data_[user_id][2] = data_[user_id][0]
            data_[user_id][2].append(item_id)
            # 更新用户的数据 
            data_[user_id][5] = item_id 

        self.data_df = dict()
        self.data_df['train'] = []
        self.data_df['dev'] = []
        self.data_df['test'] = []

        for user_id, (items_list1, items_list2,items_list3,target_item1, target_item2, target_item3) in data_.items():
            user_sequence1 = [int(user_id)] + items_list1
            positions1 = list(range(len(items_list1)))  # 使用list()确保是列表
            sequence_length1 = len(items_list1)
            target_item_id1 = target_item1

            user_sequence2 = [int(user_id)] + items_list2
            positions2 = list(range(len(items_list2)))  # 使用list()确保是列表
            sequence_length2 = len(items_list2)
            target_item_id2 = target_item2

            user_sequence3 = [int(user_id)] + items_list3
            positions3 = list(range(len(items_list3)))  # 使用list()确保是列表
            sequence_length3 = len(items_list3)
            target_item_id3 = target_item3
            
            self.data_df['train'].append([user_sequence1, positions1, sequence_length1, target_item_id1])
            self.data_df['dev'].append([user_sequence2, positions2, sequence_length2, target_item_id2])
            self.data_df['test'].append([user_sequence3, positions3, sequence_length3, target_item_id3])
        
        self.train_data = self.data_df['train']
        self.dev_data = self.data_df['dev']
        self.test_data = self.data_df['test']
        logging.info('Counting dataset statistics...')

        self.all_df = pd.concat([self.data_df_[key][key_columns] for key in ['train', 'dev', 'test']])
        self.n_users, self.n_items = self.all_df['user_id'].max() + 1, self.all_df['item_id'].max() + 2
        for key in ['dev', 'test']:
            if 'neg_items' in self.data_df_[key]:
                neg_items = np.array(self.data_df_[key]['neg_items'].tolist())
                assert (neg_items >= self.n_items).sum() == 0  # assert negative items don't include unseen ones
        logging.info('"# user": {}, "# item": {}, "# entry": {}'.format(
            self.n_users - 1, self.n_items - 1, len(self.all_df)))