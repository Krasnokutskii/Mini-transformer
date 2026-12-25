import numpy as np 


rng = np.random.default_rng(42)

vocabulary = ["I", "love", "cats", "and", "dogs", "she", "he", "it"]

d_model = 512
attention_heads = 8
context_max = 16

d_k = d_model//attention_heads # d_k and d_q are the same size for attention multiplication
d_v = 64

vocabualry_ids = [ word:index for index, word in enumerate(vocabulary) ]

embedding_matrix = rng.normal(0, 0.2, (len(vocabulary),d_model))

position_matrix = rng.normal(0, 0.2, (context_max, d_model))

W_Q = rng.normal(0, 0.2, (attention_heads, d_model, d_k))
W_K = rng.normal(0, .2, (attention_heads, d_model, d_k))
W_V = rng.normal(0, 0.2, (attention_heads, d_model, d_v))

W_O = rng.normal(0, 0.2, (attention_heads * d_v,d_model))


def tokenizer(str, vocabulary_ids):
    str = str.split()
    return [vocabulary_ids[word] for word in str]

def embedding(tokens, embeding_matrix):
    return embeding_matrix[tokens]

def positioning(token_vectors, position_matrix):
    # we use random, paper does sinc and cosins to calculate
    position_vectors = position_matrix[0:len(token_vectors)]
    return token_vectors + position_vectors

def attention(X, W_Q, W_K, W_V, d_k):
    Q = X @ W_Q 
    K = X @ W_K 
    V = X @ W_V

    score = Q @ K.T/np.sqrt(d_k)
    score = score - np.max(score, -1,keepdims=True)
    ex_score = np.exp(score)
    attention_wights = ex_score/ np.sum(ex_score,-1, keepdims=True)
    return attention_wights @ V

def multi_head(heads, W_O):
    conc = np.concatenate(heads, axis= -1)
    return conc @ W_O


sentence = "I love dogs"
tokens = tokenizer(sentence, vocabulary_ids)
embeded_tokens = embedding(tokens, embedding_matrix)
em_tokens_with_position = positioning(embeded_tokens, position_matrix)

heads = []
for i in range(attention_heads): 
    attention_head = attention(em_tokens_with_position, W_Q[i], W_K[i], W_V[i], d_k)
    heads.append(attention_head)

multi_head_attention = multi_head(heads, W_O)

# sum and normalization
embeded_tokens = embeded_tokens + multi_head_attention

gamma = np.zeros(d_model)
betta = np.ones(d_model)

def layr_normalization(x, gamme, betta, epsilon):
    
                   