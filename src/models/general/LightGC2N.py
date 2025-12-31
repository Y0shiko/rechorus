# coding: utf-8

from tqdm import tqdm
import numpy as np
from torch.utils.data import Dataset as BaseDataset
from models.BaseModel import GeneralModel
import os
import tensorflow as tf
from tensorflow.keras import layers
# from Light_config import *
import random

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
seed = 2024
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
# tf.set_random_seed(seed)


def squash(s, axis=-1, epsilon=1e-7, name=None):
    squared_norm = tf.reduce_sum(tf.square(s), axis=axis, keepdims=True)
    safe_norm = tf.sqrt(squared_norm + epsilon)
    squash_factor = squared_norm / (1. + squared_norm)
    unit_vector = s / safe_norm
    return squash_factor * unit_vector
def linear_attention(input_features, num_capsules, dim_capsule, dropout_rate):
    query, value = input_features, input_features
    key = tf.transpose(input_features, perm=[1, 0])
    attention_maps = tf.matmul(key, value)
    normed_ebd = tf.nn.softmax(attention_maps, axis=1)
    scored_ebd = tf.matmul(query, normed_ebd)
    ebd_dropout = tf.keras.layers.Dropout(rate=dropout_rate)(scored_ebd)
    map_to_caps = layers.Dense(units=num_capsules * dim_capsule, activation=None)
    caps_ebd = map_to_caps(ebd_dropout)

    return caps_ebd
def dynamic_routing(b_ij, inputs, num_outputs, routing_iterations):
    assert num_outputs == tf.shape(b_ij)[1]
    for iteration in range(routing_iterations):
        c_ij = tf.nn.softmax(b_ij, axis=2)
        s_j = tf.reduce_sum(c_ij * inputs, axis=1, keepdims=True)
        v_j = squash(s_j)
        if iteration < routing_iterations - 1:
            b_ij += tf.reduce_sum(inputs * v_j, axis=0, keepdims=True)
    return v_j
class CapsuleLayer(tf.keras.layers.Layer):
    def __init__(self, num_capsules, dim_capsule, dropout_rate, routings=0, layer_type='CONV', **kwargs):
        super(CapsuleLayer, self).__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsule = dim_capsule
        self.routings = routings
        self.layer_type = layer_type
        self.dropout_rate = dropout_rate
        
        if layer_type == 'CONV' or layer_type == 'Att_Conv':
            self.conv_layer = layers.Conv1D(
                num_capsules * dim_capsule, 
                kernel_size=1, 
                strides=1,
                padding='valid'
            )
        
        if layer_type == 'Att_Conv':
            self.layer_norm = tf.keras.layers.LayerNormalization()
        
        if layer_type == 'MDR':
            self.routing_iterations = routings

    def call(self, input_tensor):
        if self.layer_type == 'ln_att':
            # Linear Attention
            capsules = linear_attention(input_tensor, self.num_capsules, self.dim_capsule, self.dropout_rate)
            capsules = tf.reshape(capsules, (tf.shape(input_tensor)[0], self.num_capsules, self.dim_capsule))
            capsules = squash(capsules)
            return capsules
        elif self.layer_type == 'CONV':
            # Point-wise Conv1D
            conv_input = tf.expand_dims(input_tensor, axis=1)
            capsules = self.conv_layer(conv_input)
            capsules = tf.reshape(capsules, (tf.shape(input_tensor)[0], self.num_capsules, self.dim_capsule))
            capsules = squash(capsules)
            return capsules
        elif self.layer_type == 'Att_Conv':
            # Conv1D + Linear Attention
            conv_input = tf.expand_dims(input_tensor, axis=1)
            capsules_conv = self.conv_layer(conv_input)
            capsules_att = linear_attention(input_tensor, self.num_capsules, self.dim_capsule, self.dropout_rate)
            capsules_att = tf.expand_dims(capsules_att, axis=1)
            capsules = tf.add(capsules_att, capsules_conv)
            capsules = self.layer_norm(capsules)
            capsules = tf.reshape(capsules, (tf.shape(input_tensor)[0], self.num_capsules, self.dim_capsule))
            capsules = squash(capsules)
            return capsules
        elif self.layer_type == 'MDR':
            # Merge Dynamic Routing
            inputs_shape = tf.shape(input_tensor)
            num_inputs = tf.shape(input_tensor)[1]  # 获取前一层的胶囊数
            inputs = tf.reshape(input_tensor, shape=(-1, num_inputs, self.dim_capsule))
            b_ij = tf.zeros([inputs_shape[0], num_inputs, self.dim_capsule], dtype=tf.float32)
            capsules = dynamic_routing(b_ij, inputs, self.num_capsules, self.routings)
            return capsules
    
    def get_config(self):
        config = super(CapsuleLayer, self).get_config()
        config.update({
            'num_capsules': self.num_capsules,
            'dim_capsule': self.dim_capsule,
            'routings': self.routings,
            'layer_type': self.layer_type
        })
        return config
def _convert_sp_mat_to_sp_tensor(X):
    coo = X.tocoo().astype(np.float32)
    indices = np.mat([coo.row, coo.col]).transpose()
    return tf.SparseTensor(indices, coo.data, coo.shape)
def cal_loss_mean(target, pred):
    # cross_entropy loss
    loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=target, logits=pred)
    loss_mean = tf.reduce_mean(loss)

    return loss_mean

class LightGC2N(tf.keras.Model, GeneralModel):
    reader = 'LightGC2NReader'
    runner = 'LightGC2NRunner'
    extra_log_args = ['emb_size', 'batch_size']
    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=16,
	    					help='Size of embedding vectors.')
        parser.add_argument('--alpha', type=float, default=3,
	    					help='Size of embedding vectors.')
        parser.add_argument('--beta', type=float, default=0.8,
	    					help='Size of embedding vectors.')
        parser.add_argument('--num_layers', type=int, default=3,
	    					help='Size of embedding vectors.')
        parser.add_argument('--num_folded', type=int, default=16,
	    					help='Size of embedding vectors.')
        parser.add_argument('--gamma', type=float, default=0.8,
	    					help='Size of embedding vectors.')
        parser.add_argument('--gpu_index', type=str, default='0',
	    					help='Size of embedding vectors.')
        parser.add_argument('--dropout_rate', type=float, default=0.1,
	    					help='Size of embedding vectors.')
        return GeneralModel.parse_model_args(parser)
    def __init__(self, args, corpus, **kwargs):
        super(LightGC2N, self).__init__(**kwargs)
        GeneralModel.__init__(self, args, corpus)
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_index
        
        self.n_items = corpus.n_items
        self.n_users = corpus.n_users
        self.laplace_list = corpus.laplace_list

        self.num_latents = args.alpha
        self.temperature = args.beta
        self.batch_size = args.batch_size

        self.ebd_size = args.emb_size
        self.num_layers = args.num_layers
        self.num_folded = args.num_folded
        self.gamma = args.gamma
        self.dropout_rate = args.dropout_rate

        self.is_train = True
        
        # 初始化嵌入层
        self.user_embedding = tf.Variable(
            tf.random.normal([self.n_users, self.ebd_size], stddev=0.1),
            name='user_embedding',
            trainable=True
        )
        self.item_embedding = tf.Variable(
            tf.random.normal([self.n_items, self.ebd_size], stddev=0.1),
            name='item_embedding',
            trainable=True
        )
        
        # 初始化子空间基础
        self.subspace_basis = self.add_weight(
            name='subspace_basis',
            shape=[self.num_latents, self.ebd_size],
            initializer='random_normal',
            trainable=True
        )

        # 预处理拉普拉斯矩阵
        self.graph_info = self.unzip_laplace(self.laplace_list)
        
        # 定义其他层
        self.dropout_layer = tf.keras.layers.Dropout(self.dropout_rate)
        self.prediction_layer = tf.keras.layers.Dense(
            units=self.n_items, 
            activation=None,
            kernel_initializer=tf.keras.initializers.GlorotNormal()
        )
        self.layer_norm = tf.keras.layers.LayerNormalization()

    def call(self, inputs, training=None):
        user, sequence, position, length, target = inputs[:5]
        learning_rate, dropout_rate = inputs[5], inputs[6]
        
        # 图编码器
        graph_ebd_items, graph_ebd_users = self.graph_encoder(
            self.n_items, self.n_users, self.laplace_list
        )
        
        # 深度子空间聚类
        cluster_ebd, basic_seq_ebd = self.deep_subspace_clustering(
            graph_ebd_items, sequence
        )
        
        # 输出预测
        pred = self.output_prediction(
            basic_seq_ebd, graph_ebd_users, cluster_ebd, user, dropout_rate, training
        )
        
        # 计算损失
        loss_mean = cal_loss_mean(target, pred)
        loss_ssl = self.cal_loss_ssl(basic_seq_ebd, cluster_ebd)
        loss_total = loss_mean + self.gamma * loss_ssl
        
        return pred, loss_total, loss_mean, loss_ssl

    def unzip_laplace(self, laplace_list):
        unzip_info = []
        fold_len = laplace_list.shape[0] // self.num_folded
        for i_fold in range(self.num_folded):
            start = i_fold * fold_len
            if i_fold == self.num_folded - 1:
                end = laplace_list.shape[0]
            else:
                end = (i_fold + 1) * fold_len
            
            unzip_info.append(_convert_sp_mat_to_sp_tensor(laplace_list[start:end]))
        return unzip_info

    def graph_encoder(self, n_items, n_users, graph_matrix):
        # 生成邻接子矩阵集合
        graph_info = self.unzip_laplace(graph_matrix)
        ego_embeddings = tf.concat([self.item_embedding, self.user_embedding], axis=0)
        all_embeddings = [ego_embeddings]

        for k in range(self.num_layers):
            temp_embed = []
            for f in range(self.num_folded):
                temp_embed.append(tf.sparse.sparse_dense_matmul(graph_info[f], ego_embeddings))
            node_embeddings = tf.concat(temp_embed, 0)
            temp_item_ebd, temp_user_ebd = tf.split(node_embeddings, [n_items, n_users], 0)
            
            primary_items = CapsuleLayer(
                num_capsules=1, 
                dim_capsule=self.ebd_size, 
                dropout_rate=self.dropout_rate,
                routings=0,
                layer_type='Att_Conv'
            )(temp_item_ebd)
            
            primary_caps = CapsuleLayer(
                num_capsules=self.num_latents, 
                dim_capsule=self.ebd_size,
                dropout_rate=self.dropout_rate, 
                routings=1,
                layer_type='CONV'
            )(temp_user_ebd)
            
            digit_caps = CapsuleLayer(
                num_capsules=self.num_latents, 
                dim_capsule=self.ebd_size,
                dropout_rate=self.dropout_rate, 
                routings=3,
                layer_type='MDR'
            )(primary_caps)
            
            node_embeddings = tf.concat([digit_caps, primary_items], axis=0)
            node_embeddings = tf.reduce_sum(node_embeddings, axis=1)
            all_embeddings += [node_embeddings]

        all_embeddings = tf.stack(all_embeddings, 1)  # 层级聚合
        all_embeddings = tf.reduce_mean(all_embeddings, axis=1, keepdims=False)
        graph_ebd_items, graph_ebd_users = tf.split(all_embeddings, [n_items, n_users], 0)
        return graph_ebd_items, graph_ebd_users

    def deep_subspace_clustering(self, graph_ebd_items, sequence):
        basic_seq_ebd = tf.nn.embedding_lookup(graph_ebd_items, sequence)
        basic_seq_ebd = tf.reduce_max(basic_seq_ebd, axis=1)

        # 使用细化的子空间基础找到最接近的子空间
        distances = tf.sqrt(
            tf.reduce_sum(tf.square(tf.expand_dims(basic_seq_ebd, axis=1) - self.subspace_basis), axis=2)
        )  # (?, num_latents)
        clusters = tf.argmin(distances, axis=1)  # (?,)
        cluster_ebd = tf.gather(self.subspace_basis, clusters)  # (?, 16)

        return cluster_ebd, basic_seq_ebd

    def output_prediction(self, basic_seq_ebd, graph_ebd_users, clustered_seq_ebd, user, dropout_rate, training):
        user_ebd = tf.nn.embedding_lookup(graph_ebd_users, user)
        concat_ebd = tf.concat([basic_seq_ebd, clustered_seq_ebd, user_ebd], axis=1)
        concat_ebd = self.dropout_layer(concat_ebd, training=training)
        prediction = self.prediction_layer(concat_ebd)

        return prediction

    def cal_loss_ssl(self, basic_seq_ebd, cluster_ebd):
        normalize_basic_ebd = tf.nn.l2_normalize(basic_seq_ebd, axis=1)
        normalize_refined_ebd = tf.nn.l2_normalize(cluster_ebd, axis=1)

        # 计算标准化基本嵌入和细化嵌入之间的相似度矩阵
        similarity = tf.matmul(normalize_basic_ebd, normalize_refined_ebd, transpose_b=True)

        # 提取对角线元素，表示嵌入与其自身的相似度
        positive_logits = tf.linalg.diag_part(similarity) / self.temperature
        batch_size = tf.shape(normalize_basic_ebd)[0]
        diagonal_zeros = tf.zeros(batch_size, dtype=tf.float32)
        # 将相似度矩阵的对角线设置为零，避免将嵌入与自身比较
        negative_logits = tf.linalg.set_diag(similarity, diagonal_zeros) / self.temperature

        positive_loss = -tf.math.log(tf.nn.sigmoid(positive_logits))
        negative_loss = -tf.reduce_sum(tf.math.log(1 - tf.nn.sigmoid(negative_logits)), axis=1)

        num_positive = tf.cast(1, tf.float32)
        num_negative = tf.cast(batch_size - 1, tf.float32)

        # 计算最终损失
        info_nce_loss = (positive_loss + negative_loss) / (num_positive + num_negative)
        info_nce_loss = tf.reduce_mean(info_nce_loss)

        return info_nce_loss
    def model_training(self, user, sequence, position, length, target, learning_rate, dropout_rate):
    # 准备输入数据
        inputs = (user, sequence, position, length, target, learning_rate, dropout_rate)
        
        with tf.GradientTape() as tape:
            pred, loss_total, loss_mean, loss_ssl = self(inputs, training=True)
        
        gradients = tape.gradient(loss_total, self.trainable_variables)
        # 梯度裁剪
        gradients = [tf.clip_by_value(grad, -5., 5.) if grad is not None else grad 
                    for grad in gradients]
        
        optimizer_instance = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        optimizer_instance.apply_gradients(zip(gradients, self.trainable_variables))
        
        return loss_total, pred

    def model_evaluation(self, user, sequence, position, length, target, learning_rate, dropout_rate):
        inputs = (user, sequence, position, length, target, learning_rate, dropout_rate)
        pred, _, _, _ = self(inputs, training=False)
        return pred
    
    class Dataset(BaseDataset):
        def __init__(self, model, corpus, phase: str):
            self.model = model  # model object reference
            self.corpus = corpus  # reader object reference
            self.phase = phase  # train / dev / test

            self.buffer_dict = dict()
			#self.data = utils.df_to_dict(corpus.data_df[phase])#this raise the VisibleDeprecationWarning: Creating an ndarray from ragged nested sequences warning
            self.data = corpus.data_df[phase]
			# ↑ DataFrame is not compatible with multi-thread operations
        def __len__(self):
            if type(self.data) == dict:
                for key in self.data:
                    return len(self.data[key])
            return len(self.data)
        def __getitem__(self, index: int) -> dict:
            if self.model.buffer and self.phase != 'train':
                return self.buffer_dict[index]
            return self._get_feed_dict(index)
        def _get_feed_dict(self, index):
            user_id, item_ids = self.data['user_id'][index], self.data['item_id'][index]
            feed_dict = {
				'user_id': user_id,
				'item_id': item_ids
			}
            return feed_dict
        def prepare(self):
            pass