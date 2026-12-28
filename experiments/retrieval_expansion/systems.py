"""The 16 systems of the NanoBEIR study, fixed before any score is seen (design Section 3).

Revisions are pinned. Query and document prefixes come from each model card or its sentence-transformers
configuration. All run natively in transformers; no code from a model repository is executed.
"""

BGE_QUERY = 'Represent this sentence for searching relevant passages: '
WEB_QUERY = 'Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'


def dense(repo, revision, query='', doc='', max_len=512, dtype='fp16', tokens=65536, params=0):
    return dict(kind='dense', repo=repo, revision=revision, query=query, doc=doc, max_len=max_len,
                dtype=dtype, tokens=tokens, params=params)


# max_len is the smaller of the card value and 512; tokens is the starting batch budget (halved on out-of-memory).
SYSTEMS = {
    'bm25': dict(kind='bm25', params=0),
    'mpnet': dense('sentence-transformers/all-mpnet-base-v2', 'e8c3b32edf5434bc2275fc9bab85f82640a19130',
                   max_len=384, tokens=131072, params=109),
    'e5-base': dense('intfloat/e5-base-v2', 'f52bf8ec8c7124536f0efb74aca902b2995e5bcd',
                     'query: ', 'passage: ', tokens=131072, params=109),
    'e5-large': dense('intfloat/e5-large-v2', 'f169b11e22de13617baa190a028a32f3493550b6', 'query: ', 'passage: ', params=335),
    'bge-base': dense('BAAI/bge-base-en-v1.5', 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a', BGE_QUERY, tokens=131072, params=109),
    'bge-large': dense('BAAI/bge-large-en-v1.5', 'd4aa6901d3a41ba39fb536a557fa166f842b0e09', BGE_QUERY, params=335),
    'bge-m3': dense('BAAI/bge-m3', '5617a9f61b028005a4858fdac845db406aefb181', params=568),
    'mxbai-large': dense('mixedbread-ai/mxbai-embed-large-v1', 'b33106f585b9ce46904ad7443a3b52b7a63e231c', BGE_QUERY, params=335),
    'gte-base': dense('Alibaba-NLP/gte-base-en-v1.5', '892d11dc7320304e154eff120028c58cffd4e739', tokens=131072, params=137),
    'gte-large': dense('Alibaba-NLP/gte-large-en-v1.5', '64398e609b86432f369a09219c102a3eaa1d3c9e', params=434),
    'nomic': dense('nomic-ai/nomic-embed-text-v1.5', 'e9b6763023c676ca8431644204f50c2b100d9aab',
                   'search_query: ', 'search_document: ', tokens=131072, params=137),
    'arctic-l': dense('Snowflake/snowflake-arctic-embed-l-v2.0', 'ac6544c8a46e00af67e330e85a9028c66b8cfd9a', 'query: ', params=568),
    'qwen3-0.6b': dense('Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3', WEB_QUERY,
                        dtype='bf16', tokens=65536, params=596),
    'qwen3-4b': dense('Qwen/Qwen3-Embedding-4B', '5cf2132abc99cad020ac570b19d031efec650f2b', WEB_QUERY,
                      dtype='bf16', tokens=24576, params=4022),
    'qwen3-8b': dense('Qwen/Qwen3-Embedding-8B', '1d8ad4ca9b3dd8059ad90a75d4983776a23d44af', WEB_QUERY,
                      dtype='bf16', tokens=12288, params=7567),
    'e5-mistral': dense('intfloat/e5-mistral-7b-instruct', 'd62cc4417be0e3289c03dd459d1ef2d137e2554e', WEB_QUERY + ' ',
                        dtype='bf16', tokens=12288, params=7111),
}
POOL_BUILDERS = ('bm25', 'bge-base')       # cheap systems whose top documents form the pools of design Section 6

# Nano name -> (BEIR repository, evaluation split). MSMARCO uses the dev queries, as in MTEB.
DATASETS = {
    'NanoMSMARCO': ('msmarco', 'dev'), 'NanoNQ': ('nq', 'test'), 'NanoHotpotQA': ('hotpotqa', 'test'),
    'NanoFEVER': ('fever', 'test'), 'NanoClimateFEVER': ('climate-fever', 'test'), 'NanoDBPedia': ('dbpedia-entity', 'test'),
    'NanoFiQA2018': ('fiqa', 'test'), 'NanoNFCorpus': ('nfcorpus', 'test'), 'NanoQuoraRetrieval': ('quora', 'test'),
    'NanoSCIDOCS': ('scidocs', 'test'), 'NanoArguAna': ('arguana', 'test'), 'NanoSciFact': ('scifact', 'test'),
    'NanoTouche2020': ('webis-touche2020', 'test'),
}
