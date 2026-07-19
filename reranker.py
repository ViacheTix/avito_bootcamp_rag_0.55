import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
from tqdm.auto import tqdm
from catboost import CatBoostRanker, Pool
import validation
import html_processor

try:
    from rapidfuzz import fuzz
    _USE_RAPIDFUZZ = True
except ImportError:
    _USE_RAPIDFUZZ = False


def generate_features_for_candidates(
    queries: List[str],
    candidate_lists: List[List[int]],
    retriever_scores: List[Dict[int, Dict[str, float]]],
    ce_scores: List[Dict[int, float]],
    articles_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Генерирует матрицу из 45+ признаков для пар (запрос, кандидат).
    """
    if 'full_lem' not in articles_df.columns:
        articles_df = html_processor.process_articles_dataframe(articles_df)
        
    article_idx_map = {aid: idx for idx, aid in enumerate(articles_df['article_id'].values)}
    
    # Предварительно индексируем поля для быстрого доступа
    title_lem_map = dict(zip(articles_df['article_id'], [set(x.split()) for x in articles_df['title_lem']]))
    headers_lem_map = dict(zip(articles_df['article_id'], [set(x.split()) for x in articles_df['headers_lem']]))
    steps_lem_map = dict(zip(articles_df['article_id'], [set(x.split()) for x in articles_df['steps_lem']]))
    body_lem_map = dict(zip(articles_df['article_id'], [set(x.split()) for x in articles_df['body_lem']]))
    
    title_clean_map = dict(zip(articles_df['article_id'], articles_df['title_clean']))
    headers_clean_map = dict(zip(articles_df['article_id'], articles_df['headers_clean']))
    steps_clean_map = dict(zip(articles_df['article_id'], articles_df['steps_clean']))
    body_clean_map = dict(zip(articles_df['article_id'], articles_df['body_clean']))
    
    features_list = []
    
    for q_idx, q_text in enumerate(tqdm(queries, desc="Feature Engineering")):
        q_lem = html_processor.tokenize_and_lemmatize(q_text)
        q_tokens = q_lem.split()
        q_set = set(q_tokens)
        q_len_words = len(q_tokens) if q_tokens else 1
        q_len_chars = len(q_text)
        
        # Биграммы запроса для проверки фраз
        q_bigrams = set(zip(q_tokens[:-1], q_tokens[1:])) if len(q_tokens) > 1 else set()
        
        # Ранжируем кандидатов внутри запроса по скорам отбора для вычисления Reciprocal Ranks
        cand_list = candidate_lists[q_idx]
        ret_dict = retriever_scores[q_idx] if q_idx < len(retriever_scores) else {}
        ce_dict = ce_scores[q_idx] if ce_scores and q_idx < len(ce_scores) else {}
        
        # Вычисляем локальные ранги для фич
        bm25_t_ranks = {aid: r for r, aid in enumerate(sorted(cand_list, key=lambda a: ret_dict.get(a, {}).get('bm25_title', 0), reverse=True), 1)}
        bm25_f_ranks = {aid: r for r, aid in enumerate(sorted(cand_list, key=lambda a: ret_dict.get(a, {}).get('bm25_full', 0), reverse=True), 1)}
        dense_ranks = {aid: r for r, aid in enumerate(sorted(cand_list, key=lambda a: ret_dict.get(a, {}).get('dense_sim', 0), reverse=True), 1)}
        ce_ranks = {aid: r for r, aid in enumerate(sorted(cand_list, key=lambda a: ce_dict.get(a, 0), reverse=True), 1)}
        
        for aid in cand_list:
            r_scores = ret_dict.get(aid, {})
            ce_score = ce_dict.get(aid, 0.0)
            
            t_set = title_lem_map.get(aid, set())
            h_set = headers_lem_map.get(aid, set())
            s_set = steps_lem_map.get(aid, set())
            b_set = body_lem_map.get(aid, set())
            
            t_clean = title_clean_map.get(aid, "")
            h_clean = headers_clean_map.get(aid, "")
            s_clean = steps_clean_map.get(aid, "")
            b_clean = body_clean_map.get(aid, "")
            
            # Пересечения по словам
            ov_t = len(q_set & t_set)
            ov_h = len(q_set & h_set)
            ov_s = len(q_set & s_set)
            ov_b = len(q_set & b_set)
            
            jac_t = ov_t / len(q_set | t_set) if (q_set | t_set) else 0.0
            jac_h = ov_h / len(q_set | h_set) if (q_set | h_set) else 0.0
            jac_s = ov_s / len(q_set | s_set) if (q_set | s_set) else 0.0
            jac_b = ov_b / len(q_set | b_set) if (q_set | b_set) else 0.0
            
            cov_t = ov_t / q_len_words
            cov_h = ov_h / q_len_words
            cov_s = ov_s / q_len_words
            cov_b = ov_b / q_len_words
            
            # Точные вхождения фразы запроса (или биграмм)
            exact_t = 1.0 if q_text.lower() in t_clean.lower() else 0.0
            exact_h = 1.0 if q_text.lower() in h_clean.lower() else 0.0
            exact_s = 1.0 if q_text.lower() in s_clean.lower() else 0.0
            
            # Пересечение биграмм
            a_tokens_t = t_clean.lower().split()
            a_bigrams_t = set(zip(a_tokens_t[:-1], a_tokens_t[1:])) if len(a_tokens_t) > 1 else set()
            bigram_ov_t = len(q_bigrams & a_bigrams_t) / len(q_bigrams) if q_bigrams else 0.0
            
            # Нечеткое сходство RapidFuzz
            if _USE_RAPIDFUZZ and t_clean:
                fuzz_ratio_t = fuzz.ratio(q_text.lower(), t_clean.lower()) / 100.0
                fuzz_sort_t = fuzz.token_sort_ratio(q_text.lower(), t_clean.lower()) / 100.0
                fuzz_set_t = fuzz.token_set_ratio(q_text.lower(), t_clean.lower()) / 100.0
            else:
                fuzz_ratio_t = jac_t
                fuzz_sort_t = jac_t
                fuzz_set_t = jac_t
                
            if _USE_RAPIDFUZZ and h_clean:
                fuzz_sort_h = fuzz.token_sort_ratio(q_text.lower(), h_clean.lower()) / 100.0
            else:
                fuzz_sort_h = jac_h
                
            # Max-Passage Jaccard (разбиение чистого текста на чанки по 150 слов)
            b_words = b_clean.split()
            max_chunk_jac = 0.0
            for chunk_start in range(0, len(b_words), 100):
                chunk_set = set(b_words[chunk_start:chunk_start + 150])
                if chunk_set:
                    c_jac = len(q_set & chunk_set) / len(q_set | chunk_set)
                    if c_jac > max_chunk_jac:
                        max_chunk_jac = c_jac
                        
            # Reciprocal Ranks
            rr_t = 1.0 / (bm25_t_ranks[aid] + 60)
            rr_f = 1.0 / (bm25_f_ranks[aid] + 60)
            rr_d = 1.0 / (dense_ranks[aid] + 60)
            rr_ce = 1.0 / (ce_ranks[aid] + 60)
            
            features_list.append({
                'query_idx': q_idx,
                'article_id': aid,
                
                # Ранжирующие скоры
                'bm25_title': r_scores.get('bm25_title', 0.0),
                'bm25_headers': r_scores.get('bm25_headers', 0.0),
                'bm25_steps': r_scores.get('bm25_steps', 0.0),
                'bm25_full': r_scores.get('bm25_full', 0.0),
                'tfidf_char_sim': r_scores.get('tfidf_char_sim', 0.0),
                'dense_sim': r_scores.get('dense_sim', 0.0),
                'cross_encoder_score': ce_score,
                
                # Reciprocal и обычные ранги
                'rank_bm25_title': bm25_t_ranks[aid],
                'rank_bm25_full': bm25_f_ranks[aid],
                'rank_dense': dense_ranks[aid],
                'rank_ce': ce_ranks[aid],
                'rr_bm25_title': rr_t,
                'rr_bm25_full': rr_f,
                'rr_dense': rr_d,
                'rr_ce': rr_ce,
                
                # Пересечения и Jaccard
                'ov_t': ov_t, 'jac_t': jac_t, 'cov_t': cov_t,
                'ov_h': ov_h, 'jac_h': jac_h, 'cov_h': cov_h,
                'ov_s': ov_s, 'jac_s': jac_s, 'cov_s': cov_s,
                'ov_b': ov_b, 'jac_b': jac_b, 'cov_b': cov_b,
                
                # Точные совпадения и биграммы
                'exact_t': exact_t, 'exact_h': exact_h, 'exact_s': exact_s,
                'bigram_ov_t': bigram_ov_t,
                
                # Нечеткие сходства
                'fuzz_ratio_t': fuzz_ratio_t, 'fuzz_sort_t': fuzz_sort_t, 'fuzz_set_t': fuzz_set_t,
                'fuzz_sort_h': fuzz_sort_h,
                
                # Max passage
                'max_chunk_jac': max_chunk_jac,
                
                # Длины и пропорции
                'q_len_words': q_len_words,
                'title_len_words': len(t_set),
                'headers_len_words': len(h_set),
                'steps_len_words': len(s_set),
                'body_len_words': len(b_set),
                'len_ratio_title': q_len_words / (len(t_set) + 1)
            })
            
    return pd.DataFrame(features_list)


class AdvancedReRanker:
    def __init__(self, loss_function: str = 'YetiRankPairwise', iterations: int = 1200, depth: int = 6, lr: float = 0.04):
        self.loss_function = loss_function
        self.iterations = iterations
        self.depth = depth
        self.lr = lr
        self.model = None
        self.feature_names = []

    def fit(self, train_feat_df: pd.DataFrame, targets: pd.Series, query_groups: pd.Series, eval_set: Tuple[pd.DataFrame, pd.Series, pd.Series] = None):
        """
        Обучает CatBoostRanker на фичах.
        """
        ignore_cols = ['query_idx', 'article_id', 'article_id_str', 'target', 'fold', 'query_id']
        self.feature_names = [c for c in train_feat_df.columns if c not in ignore_cols]
        
        train_pool = Pool(
            data=train_feat_df[self.feature_names],
            label=targets,
            group_id=query_groups
        )
        
        eval_pool = None
        if eval_set is not None:
            eval_feat, eval_y, eval_group = eval_set
            eval_pool = Pool(
                data=eval_feat[self.feature_names],
                label=eval_y,
                group_id=eval_group
            )
            
        self.model = CatBoostRanker(
            loss_function=self.loss_function,
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.lr,
            eval_metric='MAP:top=10',
            random_seed=42,
            verbose=200
        )
        
        self.model.fit(train_pool, eval_set=eval_pool, use_best_model=True if eval_pool is not None else False)
        
    def predict(self, test_feat_df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(test_feat_df[self.feature_names])
        
    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        imp = self.model.get_feature_importance(type='PredictionValuesChange')
        return dict(sorted(zip(self.feature_names, imp), key=lambda x: x[1], reverse=True))
