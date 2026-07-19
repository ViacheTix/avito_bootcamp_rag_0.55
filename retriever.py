import numpy as np
import pandas as pd
import torch
from typing import List, Tuple, Dict, Any
from tqdm.auto import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel
import html_processor


class MultiFieldRetriever:
    def __init__(self, use_dense: bool = True, dense_model_name: str = "intfloat/multilingual-e5-base", batch_size: int = 32):
        self.use_dense = use_dense
        self.dense_model_name = dense_model_name
        self.batch_size = batch_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.bm25_title = None
        self.bm25_headers = None
        self.bm25_steps = None
        self.bm25_full = None
        
        self.tfidf_char = None
        self.char_tfidf_matrix = None
        
        self.tokenizer = None
        self.dense_model = None
        self.doc_embeddings = None
        
        self.article_ids = None
        self.article_idx_map = {}
        self.processed_articles_df = None

    def fit(self, articles_df: pd.DataFrame):
        """
        Строит индексы на основе DataFrame статей.
        """
        if 'full_lem' not in articles_df.columns:
            self.processed_articles_df = html_processor.process_articles_dataframe(articles_df)
        else:
            self.processed_articles_df = articles_df.copy()
            
        self.article_ids = self.processed_articles_df['article_id'].values
        self.article_idx_map = {aid: idx for idx, aid in enumerate(self.article_ids)}
        
        # 1. BM25 индексы с разными параметрами b (для заголовков b меньше, чтобы не штрафовать за длину)
        print("Построение BM25 индексов (title, headers, steps, full)...")
        tokenized_title = [text.split() for text in self.processed_articles_df['title_lem']]
        tokenized_headers = [text.split() for text in self.processed_articles_df['headers_lem']]
        tokenized_steps = [text.split() for text in self.processed_articles_df['steps_lem']]
        tokenized_full = [text.split() for text in self.processed_articles_df['full_lem']]
        
        self.bm25_title = BM25Okapi(tokenized_title, k1=1.2, b=0.3)
        self.bm25_headers = BM25Okapi(tokenized_headers, k1=1.2, b=0.3)
        self.bm25_steps = BM25Okapi(tokenized_steps, k1=1.5, b=0.5)
        self.bm25_full = BM25Okapi(tokenized_full, k1=1.5, b=0.75)
        
        # 2. TF-IDF символьные n-граммы для защиты от опечаток
        print("Построение TF-IDF char n-grams индекса...")
        char_corpus = (
            self.processed_articles_df['title_clean'] + " " + 
            self.processed_articles_df['headers_clean'] + " " + 
            self.processed_articles_df['steps_clean']
        ).values
        self.tfidf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        self.char_tfidf_matrix = self.tfidf_char.fit_transform(char_corpus)
        
        # 3. Семантические эмбеддинги на GPU
        if self.use_dense:
            print(f"Загрузка Bi-Encoder модели '{self.dense_model_name}' на {self.device}...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.dense_model_name)
                self.dense_model = AutoModel.from_pretrained(self.dense_model_name).to(self.device)
                self.dense_model.eval()
                
                # Подготовка пассажей для e5 (с префиксом passage:)
                passages = []
                for _, row in self.processed_articles_df.iterrows():
                    prefix = "passage: " if "e5" in self.dense_model_name.lower() else ""
                    # Берем заголовок, заголовки секций и начало текста (до 1500 символов)
                    text = f"{prefix}{row['title']} | {row['headers_clean']} | {row['steps_clean']} | {row['body_clean'][:1000]}"
                    passages.append(text)
                    
                print("Вычисление эмбеддингов для всех статей в базе...")
                self.doc_embeddings = self._embed_texts(passages, is_query=False)
            except Exception as e:
                print(f"Внимание: Ошибка при загрузке '{self.dense_model_name}': {e}. Переключение на rubert-tiny2...")
                self.dense_model_name = "cointegrated/rubert-tiny2"
                self.tokenizer = AutoTokenizer.from_pretrained(self.dense_model_name)
                self.dense_model = AutoModel.from_pretrained(self.dense_model_name).to(self.device)
                self.dense_model.eval()
                
                passages = []
                for _, row in self.processed_articles_df.iterrows():
                    text = f"{row['title']} {row['headers_clean']} {row['body_clean'][:1000]}"
                    passages.append(text)
                self.doc_embeddings = self._embed_texts(passages, is_query=False)

    def _embed_texts(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            encoded = self.tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
            with torch.no_grad():
                output = self.dense_model(**encoded)
            # Для e5 и rubert берем mean pooling или CLS
            if "e5" in self.dense_model_name.lower():
                # Mean pooling с учетом attention mask
                attention_mask = encoded['attention_mask'].unsqueeze(-1)
                sum_embeddings = torch.sum(output.last_hidden_state * attention_mask, dim=1)
                sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
                batch_emb = (sum_embeddings / sum_mask).cpu().numpy()
            else:
                # rubert-tiny2 использует CLS [0]
                batch_emb = output.last_hidden_state[:, 0, :].cpu().numpy()
                
            # Нормализация L2
            norms = np.linalg.norm(batch_emb, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            batch_emb = batch_emb / norms
            embeddings.append(batch_emb)
            
        return np.vstack(embeddings)

    def get_candidates(self, queries: List[str], top_k_per_index: int = 100, union_top_k: int = 150) -> List[List[int]]:
        """
        Для каждого запроса вычисляет скоры по всем индексам, формирует объединенный пул из топ кандидатов
        и возвращает список article_id для каждого запроса.
        """
        print(f"Отбор кандидатов для {len(queries)} запросов (top_k_per_index={top_k_per_index}, union_top_k={union_top_k})...")
        queries_lem = [html_processor.tokenize_and_lemmatize(q) for q in queries]
        
        # 1. Сбор скоров по всем BM25 индексам
        bm25_title_scores = []
        bm25_headers_scores = []
        bm25_steps_scores = []
        bm25_full_scores = []
        
        for q_lem in queries_lem:
            q_tokens = q_lem.split()
            if not q_tokens:
                bm25_title_scores.append(np.zeros(len(self.article_ids)))
                bm25_headers_scores.append(np.zeros(len(self.article_ids)))
                bm25_steps_scores.append(np.zeros(len(self.article_ids)))
                bm25_full_scores.append(np.zeros(len(self.article_ids)))
            else:
                bm25_title_scores.append(self.bm25_title.get_scores(q_tokens))
                bm25_headers_scores.append(self.bm25_headers.get_scores(q_tokens))
                bm25_steps_scores.append(self.bm25_steps.get_scores(q_tokens))
                bm25_full_scores.append(self.bm25_full.get_scores(q_tokens))
                
        # 2. Скоры TF-IDF char n-grams
        q_char_matrix = self.tfidf_char.transform(queries)
        char_sims = cosine_similarity(q_char_matrix, self.char_tfidf_matrix)
        
        # 3. Скоры Bi-Encoder
        if self.use_dense and self.doc_embeddings is not None:
            dense_queries = []
            for q in queries:
                prefix = "query: " if "e5" in self.dense_model_name.lower() else ""
                dense_queries.append(f"{prefix}{q}")
            query_embs = self._embed_texts(dense_queries, is_query=True)
            dense_sims = np.dot(query_embs, self.doc_embeddings.T)
        else:
            dense_sims = np.zeros((len(queries), len(self.article_ids)))
            
        # 4. Формируем объединение топ-кандидатов и взвешенный скор отбора
        all_candidates = []
        for i in range(len(queries)):
            cand_set = set()
            
            # Добавляем топы из каждого источника
            cand_set.update(self.article_ids[np.argsort(bm25_title_scores[i])[::-1][:top_k_per_index]])
            cand_set.update(self.article_ids[np.argsort(bm25_headers_scores[i])[::-1][:top_k_per_index]])
            cand_set.update(self.article_ids[np.argsort(bm25_steps_scores[i])[::-1][:top_k_per_index]])
            cand_set.update(self.article_ids[np.argsort(bm25_full_scores[i])[::-1][:top_k_per_index]])
            cand_set.update(self.article_ids[np.argsort(char_sims[i])[::-1][:top_k_per_index]])
            if self.use_dense:
                cand_set.update(self.article_ids[np.argsort(dense_sims[i])[::-1][:top_k_per_index]])
                
            # Чтобы выбрать лучшие union_top_k из объединенного множества (если их больше union_top_k),
            # посчитаем нормализованный ранг / взвешенную сумму для фильтрации
            cand_list = list(cand_set)
            cand_indices = [self.article_idx_map[aid] for aid in cand_list]
            
            # Быстрая нормализация скоров для кандидатов (Z-score или MinMax)
            def norm_vec(v):
                mx, mn = np.max(v), np.min(v)
                return (v - mn) / (mx - mn + 1e-9) if mx > mn else v
                
            combined_score = (
                2.0 * norm_vec(bm25_title_scores[i][cand_indices]) +
                1.5 * norm_vec(bm25_headers_scores[i][cand_indices]) +
                1.0 * norm_vec(bm25_steps_scores[i][cand_indices]) +
                1.0 * norm_vec(bm25_full_scores[i][cand_indices]) +
                1.0 * norm_vec(char_sims[i][cand_indices]) +
                (2.5 * norm_vec(dense_sims[i][cand_indices]) if self.use_dense else 0.0)
            )
            
            sorted_idx = np.argsort(combined_score)[::-1][:union_top_k]
            top_aids = [cand_list[idx] for idx in sorted_idx]
            all_candidates.append(top_aids)
            
        return all_candidates

    def get_raw_scores_for_candidates(self, queries: List[str], candidate_lists: List[List[int]]) -> List[Dict[int, Dict[str, float]]]:
        """
        Возвращает словарь фич отбора (BM25, char sim, dense sim) для заданного списка кандидатов.
        Используется на этапе Feature Engineering.
        """
        queries_lem = [html_processor.tokenize_and_lemmatize(q) for q in queries]
        q_char_matrix = self.tfidf_char.transform(queries)
        char_sims = cosine_similarity(q_char_matrix, self.char_tfidf_matrix)
        
        if self.use_dense and self.doc_embeddings is not None:
            dense_queries = [f"{'query: ' if 'e5' in self.dense_model_name.lower() else ''}{q}" for q in queries]
            query_embs = self._embed_texts(dense_queries, is_query=True)
            dense_sims = np.dot(query_embs, self.doc_embeddings.T)
        else:
            dense_sims = np.zeros((len(queries), len(self.article_ids)))
            
        scores_per_query = []
        for i, q_lem in enumerate(queries_lem):
            q_tokens = q_lem.split()
            if q_tokens:
                s_title = self.bm25_title.get_scores(q_tokens)
                s_headers = self.bm25_headers.get_scores(q_tokens)
                s_steps = self.bm25_steps.get_scores(q_tokens)
                s_full = self.bm25_full.get_scores(q_tokens)
            else:
                s_title = np.zeros(len(self.article_ids))
                s_headers = np.zeros(len(self.article_ids))
                s_steps = np.zeros(len(self.article_ids))
                s_full = np.zeros(len(self.article_ids))
                
            q_dict = {}
            for aid in candidate_lists[i]:
                idx = self.article_idx_map.get(aid, 0)
                q_dict[aid] = {
                    'bm25_title': float(s_title[idx]),
                    'bm25_headers': float(s_headers[idx]),
                    'bm25_steps': float(s_steps[idx]),
                    'bm25_full': float(s_full[idx]),
                    'tfidf_char_sim': float(char_sims[i, idx]),
                    'dense_sim': float(dense_sims[i, idx])
                }
            scores_per_query.append(q_dict)
            
        return scores_per_query
