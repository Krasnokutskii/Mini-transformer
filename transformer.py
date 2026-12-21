import numpy as np 


def softmax(x):
    x = x -np.max(x, axis= -1, keepdims= True)
    exp_values = np.exp(x)
    return exp_values/ np.sum(exp_values, axis=-1, keepdims=True)


def attention_head(x, W_Q, W_K, W_V):
    Q = x @ W_Q # query of all tokens
    K = x @ W_K # key of all tokens
    V = x @ W_V # value of all tokens


    # attention
    attention_score = Q @ K.T / np.sqrt(W_Q.shape[-1]) 

    # mask
    temp_matrix = np.ones_like(attention_score, dtype= bool)
    triangular_part_of_matrix = np.triu(temp_matrix, k= 1)

    attention_score[triangular_part_of_matrix] = -np.inf
    attention_weights = softmax(attention_score)

    head_output = attention_weights  @ V
    return head_output


rng = np.random.default_rng(40)
dimension_model = 8
number_of_heads = 2
context_max = 16 # 16 words max context

vocabulary = ["I", "love", "cats", "dogs", "you", "he", "she", "it", "hate", "see"]
word_to_index = {word: index for index, word in enumerate(vocabulary)}

embeding_matrix = rng.normal(loc= 0, scale= 0.2, size= (len(vocabulary), dimension_model))

sentence = "I love cats"
token_ids= [word_to_index[word] for word in sentence.split()]
token_vectors = embeding_matrix[token_ids]

position_matrix = rng.normal(loc=0, scale= 0.2, size= (context_max, dimension_model))

prompt_words_positions = position_matrix[:len(token_ids)]

vecotrs_after_position_added = token_vectors + prompt_words_positions # 

dimension_heads = dimension_model// number_of_heads

head_size = (number_of_heads, dimension_model, dimension_heads)

W_Q = rng.normal(loc=0, scale= 0.2, size= head_size) 
W_K = rng.normal(loc=0, scale= 0.2, size= head_size)
W_V = rng.normal(loc=0, scale= 0.2, size= head_size)

head_output = []

for i in range(number_of_heads):
    output = attention_head(vecotrs_after_position_added, W_Q[i], W_K[i], W_V[i])
    head_output.append(output)

combined_heads = np.concatenate(head_output, axis= 1)

W_O = rng.normal(0, 0.2, (dimension_model, dimension_model)) # 8,8

attention_output = combined_heads @ W_O

print(W_Q.shape)               # (2, 8, 4)
print(head_output[0].shape)    # (3, 4)
print(head_output[1].shape)    # (3, 4)
print(combined_heads.shape)    # (3, 8)
print(attention_output.shape)  # (3, 8)