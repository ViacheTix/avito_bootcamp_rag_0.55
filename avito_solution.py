# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: torch_m1
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Двухэтапный поиск статей
#
# Используемые библиотеки:
# 1. `pandas` и `BeautifulSoup` парсинг / обработка данных.
# 2. `sklearn` для лексического бейзлайна.
# 3. `PyTorch` и `transformers` (`rubert-tiny2`) для семантических эмбеддингов.
# 4. `CatBoostRanker` для переранжирования топ-кандидатов для максимизации MAP@10.
#

# %%
# # !pip install -q -r requirements.txt

# %%
# Скачивание и распаковка данных
import os
import requests
import zipfile
import io

DATA_DIR = "candidate_public"
ARCHIVE_URL = "https://www.dropbox.com/scl/fi/v5hheavft3kw800kpabex/candidate_public.zip?rlkey=aalce34t5eohri4atk5fur1r4&st=2y96nmvt&dl=1"

# Пути к датасетам
ARTICLES_PATH = f"{DATA_DIR}/candidate_data/articles.f"
CALIBRATION_PATH = f"{DATA_DIR}/candidate_data/calibration.f"
TEST_PATH = f"{DATA_DIR}/candidate_data/test.f"

if not os.path.exists(DATA_DIR):
    print("Папки с данными – идет скачивание...")
    try:
        response = requests.get(ARCHIVE_URL, stream=True)
        response.raise_for_status()
        
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            zip_ref.extractall(".")
            
        print("Данные скачаны и распакованы.")
    except Exception as e:
        print(f"Ошибка при скачивании: {e}")
        print("Пожалуйста, скачайте архив вручную и распакуйте.")
else:
    print(f"Папка '{DATA_DIR}' уже существует. Скачивание пропущено.")


# %%
# Импорт необходимых библиотек
import pandas as pd
import numpy as np
import torch
import warnings
from bs4 import BeautifulSoup
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem.snowball import SnowballStemmer
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
from catboost import CatBoostRanker, Pool
from tqdm.auto import tqdm

warnings.filterwarnings('ignore')
tqdm.pandas()


# %% [markdown]
# ## 1. Загрузка и предобработка данных
# Загрузим файлы формата feather и очистим статьи от HTML-тегов.
#

# %%
# Загрузка данных
print("Загрузка данных...")
articles_df = pd.read_feather(ARTICLES_PATH)
calib_df = pd.read_feather(CALIBRATION_PATH)
test_df = pd.read_feather(TEST_PATH)

# Функция для очистки HTML
def clean_html(html_text):
    if not isinstance(html_text, str):
        return ""
    soup = BeautifulSoup(html_text, "html.parser")
    return soup.get_text(separator=" ", strip=True)

stemmer = SnowballStemmer("russian")
def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    words = re.findall(r'\w+', text.lower())
    return " ".join([stemmer.stem(w) for w in words])

print("Очистка HTML текстов и стемминг...")
articles_df['clean_body'] = articles_df['body'].progress_apply(clean_html)
articles_df['stemmed_title'] = articles_df['title'].progress_apply(preprocess_text)
articles_df['stemmed_body'] = articles_df['clean_body'].progress_apply(preprocess_text)
articles_df['stemmed_full'] = articles_df['stemmed_title'] + " " + articles_df['stemmed_body']
articles_df['full_text'] = articles_df['title'] + " " + articles_df['clean_body']


# %% [markdown]
# ## 2. Отбор кандидатов (Retrieve)
# Создадим два индекса: лексический (TF-IDF) и семантический (PyTorch embeddings). 
# Это позволит нам быстро отбирать топ-K кандидатов для каждого запроса.
#

# %%
# BM25
print("Обучение BM25 индекса...")
tokenized_corpus = [text.split() for text in articles_df['stemmed_full']]
bm25 = BM25Okapi(tokenized_corpus)

tokenized_titles = [text.split() for text in articles_df['stemmed_title']]
bm25_title = BM25Okapi(tokenized_titles)

article_ids = articles_df['article_id'].values

def get_bm25_candidates(queries, top_k=100):
    candidates = []
    for q in queries:
        q_tokens = preprocess_text(q).split()
        if not q_tokens:
            candidates.append([])
            continue
        scores = bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        cands = [(article_ids[idx], scores[idx]) for idx in top_indices]
        candidates.append(cands)
    return candidates

# rubert-tiny2
print("Загрузка модели rubert-tiny2...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_name = "cointegrated/rubert-tiny2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)

def embed_texts(texts, batch_size=64):
    model.eval()
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i+batch_size].tolist() if isinstance(texts, pd.Series) else texts[i:i+batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
        with torch.no_grad():
            output = model(**encoded)
        # Использование [CLS] токена для rubert-tiny2
        batch_emb = output.last_hidden_state[:, 0, :]
        embeddings.append(batch_emb.cpu().numpy())
    return np.vstack(embeddings)

print("Векторизация базы статей...")
article_embs = embed_texts(articles_df['full_text'])

def get_semantic_candidates(queries, top_k=100):
    query_embs = embed_texts(queries)
    # Косинусное сходство с использованием скалярного произведения, т.к. далее можем нормализовать
    query_embs_norm = query_embs / np.linalg.norm(query_embs, axis=1, keepdims=True)
    article_embs_norm = article_embs / np.linalg.norm(article_embs, axis=1, keepdims=True)
    
    sims = np.dot(query_embs_norm, article_embs_norm.T)
    
    candidates = []
    for i in range(len(queries)):
        top_indices = np.argsort(sims[i])[::-1][:top_k]
        cands = [(article_ids[idx], sims[i][idx]) for idx in top_indices]
        candidates.append(cands)
    return candidates



# %% [markdown]
# ## 3. Подготовка датасета для переранжирования
# Соберем топ-К кандидатов для каждого запроса из `calibration.f`. Если кандидат есть в `ground_truth` – это позитивный пример (target=1). Иначе негативный (target=0).
# Также добавим признаки: скор TF-IDF, скор Embeddings, длины запроса и документа.
#

# %%
print("Генерация признаков для обучающей выборки (calibration)...")

# Парсинг ground truth
calib_df['gt_set'] = calib_df['ground_truth'].apply(lambda x: set(map(int, str(x).split())))

# Получение кандидатов
calib_queries = calib_df['query_text'].tolist()
bm25_cands = get_bm25_candidates(calib_queries, top_k=100)
sem_cands = get_semantic_candidates(calib_queries, top_k=100)

# Сборка датасета
train_data = []

# Для быстрого поиска длин и токенов
article_lengths = dict(zip(articles_df['article_id'], articles_df['full_text'].apply(len)))
article_title_stems = dict(zip(articles_df['article_id'], articles_df['stemmed_title'].apply(lambda x: set(x.split()))))
article_body_stems = dict(zip(articles_df['article_id'], articles_df['stemmed_body'].apply(lambda x: set(x.split()))))
article_idx_map = {aid: idx for idx, aid in enumerate(articles_df['article_id'].values)}

for i, row in calib_df.iterrows():
    qid = row['query_id']
    q_text = row['query_text']
    gt = row['gt_set']
    
    # Объединяем кандидатов из обоих источников
    cand_dict = {}
    
    for aid, score in bm25_cands[i]:
        if aid not in cand_dict: cand_dict[aid] = {'bm25': score, 'sem': 0.0}
        else: cand_dict[aid]['bm25'] = score
            
    for aid, score in sem_cands[i]:
        if aid not in cand_dict: cand_dict[aid] = {'bm25': 0.0, 'sem': score}
        else: cand_dict[aid]['sem'] = score
            
    # Добавляем все GT
    for aid in gt:
        if aid not in cand_dict:
            cand_dict[aid] = {'bm25': 0.0, 'sem': 0.0}
            
    q_tokens = preprocess_text(q_text).split()
    q_set = set(q_tokens)
    q_len_words = len(q_tokens)
    
    # Формируем строки
    for aid, scores in cand_dict.items():
        target = 1 if aid in gt else 0
        a_idx = article_idx_map.get(aid, 0)
        
        # bm25_title
        if q_tokens:
            bm25_t_score = bm25_title.get_scores(q_tokens)[a_idx]
        else:
            bm25_t_score = 0.0
            
        t_set = article_title_stems.get(aid, set())
        b_set = article_body_stems.get(aid, set())
        
        overlap_title = len(q_set & t_set)
        overlap_body = len(q_set & b_set)
        jaccard_title = overlap_title / len(q_set | t_set) if (q_set | t_set) else 0.0
        jaccard_body = overlap_body / len(q_set | b_set) if (q_set | b_set) else 0.0
        
        train_data.append({
            'query_id': qid,
            'article_id': aid,
            'bm25_score': scores['bm25'],
            'bm25_title_score': bm25_t_score,
            'sem_score': scores['sem'],
            'q_len_words': q_len_words,
            'doc_len': article_lengths.get(aid, 0),
            'title_len_words': len(t_set),
            'body_len_words': len(b_set),
            'overlap_title': overlap_title,
            'overlap_body': overlap_body,
            'jaccard_title': jaccard_title,
            'jaccard_body': jaccard_body,
            'target': target
        })

train_df = pd.DataFrame(train_data)
# Сортировка по query_id обязательна для CatBoostRanker
train_df = train_df.sort_values(by='query_id').reset_index(drop=True)
print(f"Размер обучающей выборки: {len(train_df)} пар (запрос-документ)")


# %% [markdown]
# ## 4. Обучение CatBoostRanker
# Обучим модель градиентного бустинга, которая научится оптимально взвешивать TF-IDF и Semantic скоры для повышения метрики MAP@10. Мы используем функцию потерь YetiRank.
#

# %%
print("Обучение CatBoostRanker...")
features = ['bm25_score', 'bm25_title_score', 'sem_score', 'q_len_words', 'doc_len', 'title_len_words', 'body_len_words', 'overlap_title', 'overlap_body', 'jaccard_title', 'jaccard_body']

train_pool = Pool(
    data=train_df[features],
    label=train_df['target'],
    group_id=train_df['query_id']
)

ranker = CatBoostRanker(
    loss_function='YetiRank',
    iterations=1000,
    depth=6,
    learning_rate=0.05,
    verbose=100
)

ranker.fit(train_pool)
print("Важность признаков:", dict(zip(features, ranker.get_feature_importance(data=train_pool))))


# %% [markdown]
# ## 5. Инференс на тестовой выборке
# Применим пайплайн к `test.f`. Отберем кандидатов, сгенерируем фичи, отскорим `CatBoost` и выберем топ-10.
#

# %%
print("Инференс на test.f...")
test_queries = test_df['query_text'].tolist()

# 1. Отбор кандидатов (Recall)
print("Отбор кандидатов (BM25)...")
test_bm25_cands = get_bm25_candidates(test_queries, top_k=100)
print("Отбор кандидатов (Semantic)...")
test_sem_cands = get_semantic_candidates(test_queries, top_k=100)

# 2. Ранжирование (Re-rank)
answers = []

print("Переранжирование CatBoost и формирование ответа...")
for i, row in tqdm(test_df.iterrows(), total=len(test_df)):
    qid = row['query_id']
    q_text = row['query_text']
    
    cand_dict = {}
    for aid, score in test_bm25_cands[i]:
        cand_dict[aid] = {'bm25': score, 'sem': 0.0}
    for aid, score in test_sem_cands[i]:
        if aid in cand_dict: cand_dict[aid]['sem'] = score
        else: cand_dict[aid] = {'bm25': 0.0, 'sem': score}
            
    cands_list = list(cand_dict.keys())
    
    if not cands_list:
        answers.append("")
        continue
        
    q_tokens = preprocess_text(q_text).split()
    q_set = set(q_tokens)
    q_len_words = len(q_tokens)
        
    test_features = []
    for aid in cands_list:
        a_idx = article_idx_map.get(aid, 0)
        
        if q_tokens:
            bm25_t_score = bm25_title.get_scores(q_tokens)[a_idx]
        else:
            bm25_t_score = 0.0
            
        t_set = article_title_stems.get(aid, set())
        b_set = article_body_stems.get(aid, set())
        
        overlap_title = len(q_set & t_set)
        overlap_body = len(q_set & b_set)
        jaccard_title = overlap_title / len(q_set | t_set) if (q_set | t_set) else 0.0
        jaccard_body = overlap_body / len(q_set | b_set) if (q_set | b_set) else 0.0
            
        test_features.append({
            'bm25_score': cand_dict[aid]['bm25'],
            'bm25_title_score': bm25_t_score,
            'sem_score': cand_dict[aid]['sem'],
            'q_len_words': q_len_words,
            'doc_len': article_lengths.get(aid, 0),
            'title_len_words': len(t_set),
            'body_len_words': len(b_set),
            'overlap_title': overlap_title,
            'overlap_body': overlap_body,
            'jaccard_title': jaccard_title,
            'jaccard_body': jaccard_body
        })
        
    test_feat_df = pd.DataFrame(test_features)
    
    # Предсказание скоров
    preds = ranker.predict(test_feat_df[features])
    
    # Сортировка по скору по убыванию
    sorted_indices = np.argsort(preds)[::-1]
    
    # Берем топ-10
    top_10_aids = [str(cands_list[idx]) for idx in sorted_indices[:10]]
    
    # Соединяем пробелом
    answers.append(" ".join(top_10_aids))

# 3. Сохранение результата
test_df['answer'] = answers
test_df[['query_id', 'answer']].to_csv("answer.csv", index=False)
print("Файл answer.csv успешно сгенерирован!")

# %% [markdown]
# ## 6. Генерация ответа для новых данных
# Функция для инференса на новой тестовой выборке.

# %%
def generate_submission(test_file_path, output_file="answer.csv"):
    """
    Загружает новые тестовые данные, прогоняет через обученный пайплайн и сохраняет результат.
    """
    print(f"Загрузка новых тестовых данных из {test_file_path}...")
    if test_file_path.endswith('.f') or test_file_path.endswith('.feather'):
        new_test_df = pd.read_feather(test_file_path)
    else:
        new_test_df = pd.read_csv(test_file_path)
        
    new_test_queries = new_test_df['query_text'].tolist()

    print("Отбор кандидатов (BM25)...")
    test_bm25_cands = get_bm25_candidates(new_test_queries, top_k=100)
    print("Отбор кандидатов (Semantic)...")
    test_sem_cands = get_semantic_candidates(new_test_queries, top_k=100)

    answers = []
    print("Переранжирование CatBoost и формирование ответа...")
    for i, row in tqdm(new_test_df.iterrows(), total=len(new_test_df)):
        qid = row['query_id']
        q_text = row['query_text']
        
        cand_dict = {}
        for aid, score in test_bm25_cands[i]:
            cand_dict[aid] = {'bm25': score, 'sem': 0.0}
        for aid, score in test_sem_cands[i]:
            if aid in cand_dict: cand_dict[aid]['sem'] = score
            else: cand_dict[aid] = {'bm25': 0.0, 'sem': score}
                
        cands_list = list(cand_dict.keys())
        
        if not cands_list:
            answers.append("")
            continue
            
        q_tokens = preprocess_text(q_text).split()
        q_set = set(q_tokens)
        q_len_words = len(q_tokens)
            
        test_features = []
        for aid in cands_list:
            a_idx = article_idx_map.get(aid, 0)
            
            if q_tokens:
                bm25_t_score = bm25_title.get_scores(q_tokens)[a_idx]
            else:
                bm25_t_score = 0.0
                
            t_set = article_title_stems.get(aid, set())
            b_set = article_body_stems.get(aid, set())
            
            overlap_title = len(q_set & t_set)
            overlap_body = len(q_set & b_set)
            jaccard_title = overlap_title / len(q_set | t_set) if (q_set | t_set) else 0.0
            jaccard_body = overlap_body / len(q_set | b_set) if (q_set | b_set) else 0.0
                
            test_features.append({
                'bm25_score': cand_dict[aid]['bm25'],
                'bm25_title_score': bm25_t_score,
                'sem_score': cand_dict[aid]['sem'],
                'q_len_words': q_len_words,
                'doc_len': article_lengths.get(aid, 0),
                'title_len_words': len(t_set),
                'body_len_words': len(b_set),
                'overlap_title': overlap_title,
                'overlap_body': overlap_body,
                'jaccard_title': jaccard_title,
                'jaccard_body': jaccard_body
            })
            
        test_feat_df = pd.DataFrame(test_features)
        
        # Предсказание скоров
        preds = ranker.predict(test_feat_df[features])
        
        # Сортировка по скору по убыванию
        sorted_indices = np.argsort(preds)[::-1]
        
        # Берем топ-10
        top_10_aids = [str(cands_list[idx]) for idx in sorted_indices[:10]]
        
        # Соединяем пробелом
        answers.append(" ".join(top_10_aids))

    new_test_df['answer'] = answers
    new_test_df[['query_id', 'answer']].to_csv(output_file, index=False)
    print(f"Файл {output_file} успешно сгенерирован для новых данных!")


# generate_submission("", "answer_new.csv")
