import os
import numpy as np
import pandas as pd
import warnings
from typing import List, Dict, Set
from tqdm.auto import tqdm

import html_processor
import validation
from retriever import MultiFieldRetriever
from cross_encoder import CrossEncoderRanker
from reranker import generate_features_for_candidates, AdvancedReRanker

warnings.filterwarnings('ignore')

DATA_DIR = "candidate_public/candidate_data"
if not os.path.exists(DATA_DIR):
    # Фолбек на текущую папку
    DATA_DIR = "."

ARTICLES_PATH = f"{DATA_DIR}/articles.f" if os.path.exists(f"{DATA_DIR}/articles.f") else "articles.f"
CALIBRATION_PATH = f"{DATA_DIR}/calibration.f" if os.path.exists(f"{DATA_DIR}/calibration.f") else "calibration.f"
TEST_PATH = f"{DATA_DIR}/test.f" if os.path.exists(f"{DATA_DIR}/test.f") else "test.f"

CACHE_DIR = "cache_processed"
os.makedirs(CACHE_DIR, exist_ok=True)


def load_and_preprocess_articles(articles_path: str) -> pd.DataFrame:
    cache_file = os.path.join(CACHE_DIR, "articles_processed.feather")
    if os.path.exists(cache_file):
        print(f"Загрузка обработанных статей из кэша: {cache_file}")
        return pd.read_feather(cache_file)
        
    print(f"Загрузка сырых статей из {articles_path} и полная предобработка...")
    raw_df = pd.read_feather(articles_path)
    processed_df = html_processor.process_articles_dataframe(raw_df)
    
    print(f"Сохранение в кэш: {cache_file}")
    processed_df.to_feather(cache_file)
    return processed_df


def run_oof_pipeline(
    articles_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    retriever: MultiFieldRetriever,
    ce_ranker: CrossEncoderRanker,
    union_top_k: int = 150
):
    print("\n=======================================================")
    print("           ЗАПУСК OOF КРОСС-ВАЛИДАЦИИ (5 ФОЛДОВ)         ")
    print("=======================================================")
    
    # 0. Разбиваем на фолды
    calib_df = validation.get_cv_folds(calib_df, n_splits=5, seed=42)
    calib_queries = calib_df['query_text'].tolist()
    calib_gts = validation.parse_ground_truth(calib_df['ground_truth'])
    
    # 1. Отбор кандидатов (Recall)
    print("\n[ЭТАП 1] Отбор кандидатов (Multi-Field BM25 + TFIDF Char + Dense e5)...")
    calib_candidates = retriever.get_candidates(calib_queries, top_k_per_index=100, union_top_k=union_top_k)
    retriever_scores = retriever.get_raw_scores_for_candidates(calib_queries, calib_candidates)
    
    recall_150 = validation.compute_recall_at_k(calib_candidates, calib_gts, k=union_top_k)
    recall_100 = validation.compute_recall_at_k(calib_candidates, calib_gts, k=100)
    print(f"--> Recall@100 после отбора: {recall_100:.4f}")
    print(f"--> Recall@{union_top_k} после отбора: {recall_150:.4f}")
    
    # 2. Вычисление скоров Cross-Encoder
    print("\n[ЭТАП 2] Вычисление Cross-Encoder логитов для всех отобранных кандидатов...")
    ce_scores = ce_ranker.score_candidates(calib_queries, calib_candidates, articles_df)
    
    # Проверим качество соло Cross-Encoder (без CatBoost)
    solo_ce_preds = []
    for i, cands in enumerate(calib_candidates):
        sorted_cands = sorted(cands, key=lambda aid: ce_scores[i].get(aid, 0.0), reverse=True)
        solo_ce_preds.append(sorted_cands[:10])
    solo_ce_map = validation.compute_map_at_k(solo_ce_preds, calib_gts, k=10)
    print(f"--> Solo Cross-Encoder MAP@10 (без табличного переранжировщика): {solo_ce_map:.4f}")
    
    # 3. Генерация фич для обучающей выборки
    print("\n[ЭТАП 3] Генерация матрицы 45+ признаков для CatBoostRanker...")
    feat_df = generate_features_for_candidates(
        calib_queries,
        calib_candidates,
        retriever_scores,
        ce_scores,
        articles_df
    )
    
    # Добавляем таргет и fold/group_id в feat_df (векторизованно и безопасно по типам int -> str)
    feat_df['article_id_str'] = feat_df['article_id'].astype(int).astype(str)
    target_list = [
        1 if aid_str in calib_gts[int(q_idx)] else 0
        for q_idx, aid_str in zip(feat_df['query_idx'], feat_df['article_id_str'])
    ]
    feat_df['target'] = target_list
    feat_df['fold'] = feat_df['query_idx'].map(lambda idx: calib_df.loc[int(idx), 'fold'])
    feat_df['query_id'] = feat_df['query_idx'].map(lambda idx: calib_df.loc[int(idx), 'query_id'])
    
    # 4. Обучение и оценка по фолдам (Out-of-Fold)
    print("\n[ЭТАП 4] Обучение CatBoostRanker на 5 фолдах и расчет финального OOF MAP@10...")
    oof_predictions = [[] for _ in range(len(calib_df))]
    fold_maps = []
    models = []
    
    for fold in range(5):
        print(f"\n--- Обучение на фолде {fold + 1}/5 ---")
        train_mask = feat_df['fold'] != fold
        val_mask = feat_df['fold'] == fold
        
        train_sub = feat_df[train_mask]
        val_sub = feat_df[val_mask]
        
        ranker = AdvancedReRanker(loss_function='YetiRankPairwise', iterations=1000, depth=6, lr=0.04)
        ranker.fit(
            train_feat_df=train_sub,
            targets=train_sub['target'],
            query_groups=train_sub['query_id'],
            eval_set=(val_sub, val_sub['target'], val_sub['query_id'])
        )
        models.append(ranker)
        
        # Предсказание на валидации
        val_sub['pred_score'] = ranker.predict(val_sub)
        
        # Собираем топ-10 для каждого запроса в фолде
        val_q_indices = val_sub['query_idx'].unique()
        for q_idx in val_q_indices:
            sub_q = val_sub[val_sub['query_idx'] == q_idx]
            sorted_aids = sub_q.sort_values('pred_score', ascending=False)['article_id'].astype(int).astype(str).tolist()[:10]
            oof_predictions[int(q_idx)] = sorted_aids
            
        fold_gt = [calib_gts[q] for q in val_q_indices]
        fold_pred = [oof_predictions[q] for q in val_q_indices]
        f_map = validation.compute_map_at_k(fold_pred, fold_gt, k=10)
        fold_maps.append(f_map)
        print(f"--> MAP@10 на фолде {fold + 1}: {f_map:.4f}")
        
    oof_map = validation.compute_map_at_k(oof_predictions, calib_gts, k=10)
    print("\n=======================================================")
    print(f"      ИТОГОВЫЙ OOF MAP@10 НА CALIBRATION.F: {oof_map:.4f}      ")
    print("=======================================================")
    
    # 5. Анализ ошибок (Error Analysis)
    print("\n[ЭТАП 5] Анализ худших предсказаний (Error Analysis)...")
    aps = [validation.compute_ap_at_k(p, g, k=10) for p, g in zip(oof_predictions, calib_gts)]
    calib_df['oof_ap'] = aps
    calib_df['oof_pred'] = [" ".join(p) for p in oof_predictions]
    
    worst_df = calib_df.sort_values('oof_ap').head(5)
    for _, row in worst_df.iterrows():
        print(f"\n[Запрос ID {row['query_id']} | AP@10: {row['oof_ap']:.4f}]")
        print(f"Текст вопроса: {row['query_text']}")
        print(f"Правильные статьи (GT): {row['ground_truth']}")
        print(f"Наши топ-10 предсказаний: {row['oof_pred']}")
        
    # Вывод важности признаков по усредненной модели
    print("\n--- Топ-15 самых важных признаков CatBoost ---")
    avg_imp = {}
    for m in models:
        for k, v in m.get_feature_importance().items():
            avg_imp[k] = avg_imp.get(k, 0.0) + v / len(models)
    sorted_imp = sorted(avg_imp.items(), key=lambda x: x[1], reverse=True)[:15]
    for k, v in sorted_imp:
        print(f"{k:25s}: {v:.2f}")
        
    return oof_map, models, feat_df


def generate_final_submission(
    articles_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    retriever: MultiFieldRetriever,
    ce_ranker: CrossEncoderRanker,
    output_path: str = "answer.csv",
    union_top_k: int = 150
):
    print("\n=======================================================")
    print("        ГЕНЕРАЦИЯ ФИНАЛЬНОГО ОТВЕТА ДЛЯ TEST.F         ")
    print("=======================================================")
    
    # 1. Сначала переобучаем финальный CatBoostRanker на ВСЕХ 500 запросах calibration.f
    print("\nОбучение финального CatBoostRanker на 100% данных calibration.f...")
    calib_queries = calib_df['query_text'].tolist()
    calib_gts = validation.parse_ground_truth(calib_df['ground_truth'])
    
    calib_candidates = retriever.get_candidates(calib_queries, top_k_per_index=100, union_top_k=union_top_k)
    retriever_scores = retriever.get_raw_scores_for_candidates(calib_queries, calib_candidates)
    ce_scores = ce_ranker.score_candidates(calib_queries, calib_candidates, articles_df)
    
    train_feat_df = generate_features_for_candidates(calib_queries, calib_candidates, retriever_scores, ce_scores, articles_df)
    
    train_feat_df['article_id_str'] = train_feat_df['article_id'].astype(int).astype(str)
    train_feat_df['target'] = [
        1 if aid_str in calib_gts[int(q_idx)] else 0
        for q_idx, aid_str in zip(train_feat_df['query_idx'], train_feat_df['article_id_str'])
    ]
    train_feat_df['query_id'] = train_feat_df['query_idx'].map(lambda idx: calib_df.loc[int(idx), 'query_id'])
    
    final_ranker = AdvancedReRanker(loss_function='YetiRankPairwise', iterations=1100, depth=6, lr=0.04)
    final_ranker.fit(train_feat_df, train_feat_df['target'], train_feat_df['query_id'])
    
    # 2. Инференс на test.f
    print(f"\nИнференс на {len(test_df)} запросах из test.f...")
    test_queries = test_df['query_text'].tolist()
    test_candidates = retriever.get_candidates(test_queries, top_k_per_index=100, union_top_k=union_top_k)
    test_ret_scores = retriever.get_raw_scores_for_candidates(test_queries, test_candidates)
    test_ce_scores = ce_ranker.score_candidates(test_queries, test_candidates, articles_df)
    
    test_feat_df = generate_features_for_candidates(test_queries, test_candidates, test_ret_scores, test_ce_scores, articles_df)
    test_feat_df['pred_score'] = final_ranker.predict(test_feat_df)
    
    # 3. Формирование строк ответа
    answers = []
    for q_idx in range(len(test_df)):
        sub_q = test_feat_df[test_feat_df['query_idx'] == q_idx]
        if len(sub_q) == 0:
            # Если вдруг нет кандидатов
            answers.append("")
        else:
            sorted_aids = sub_q.sort_values('pred_score', ascending=False)['article_id'].astype(int).astype(str).tolist()
            # Убираем дубликаты с сохранением порядка и берем ровно до 10
            seen = set()
            top_10 = []
            for aid in sorted_aids:
                if aid not in seen:
                    seen.add(aid)
                    top_10.append(aid)
                if len(top_10) == 10:
                    break
            answers.append(" ".join(top_10))
            
    test_df['answer'] = answers
    
    # Строгая валидация перед сохранением
    assert len(test_df) == 500, f"Ожидалось 500 строк в ответе, получено {len(test_df)}"
    assert test_df['answer'].isna().sum() == 0, "В колонке answer найдены NaN!"
    
    test_df[['query_id', 'answer']].to_csv(output_path, index=False)
    print(f"\nФайл {output_path} успешно сохранен и прошел все строгие проверки формата!")
    

if __name__ == "__main__":
    print("Загрузка данных...")
    articles_df = load_and_preprocess_articles(ARTICLES_PATH)
    calib_df = pd.read_feather(CALIBRATION_PATH)
    test_df = pd.read_feather(TEST_PATH)
    
    # Инициализация систем отбора
    retriever = MultiFieldRetriever(use_dense=True, dense_model_name="intfloat/multilingual-e5-base", batch_size=32)
    retriever.fit(articles_df)
    
    ce_ranker = CrossEncoderRanker(model_name="BAAI/bge-reranker-base", batch_size=32)
    
    # Запуск OOF валидации
    oof_map, models, feat_df = run_oof_pipeline(articles_df, calib_df, retriever, ce_ranker, union_top_k=150)
    
    # Генерация финального сабмита
    generate_final_submission(articles_df, calib_df, test_df, retriever, ce_ranker, output_path="answer.csv", union_top_k=150)
