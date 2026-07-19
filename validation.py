import numpy as np
import pandas as pd
from typing import List, Union, Set, Dict
from sklearn.model_selection import KFold


def compute_ap_at_k(preds: List[Union[int, str]], gt: Union[Set[Union[int, str]], List[Union[int, str]]], k: int = 10) -> float:
    """
    Вычисляет AP@k для одного запроса.
    
    Формула:
    AP@10 = (1 / min(|R_q|, 10)) * sum_{i=1}^k [p_i in R_q] * Precision@i
    где Precision@i = (число релевантных в топ-i) / i
    """
    if not gt:
        return 0.0
        
    gt_set = set(map(str, gt))
    preds_k = [str(p) for p in preds[:k]]
    
    if not preds_k or not gt_set:
        return 0.0
        
    hits = 0
    sum_precisions = 0.0
    seen = set()
    
    for i, p in enumerate(preds_k, start=1):
        if p in gt_set and p not in seen:
            seen.add(p)
            hits += 1
            precision_at_i = hits / i
            sum_precisions += precision_at_i
            
    denominator = min(len(gt_set), k)
    if denominator == 0:
        return 0.0
        
    return sum_precisions / denominator


def compute_map_at_k(all_preds: List[List[Union[int, str]]], all_gts: List[Union[Set[Union[int, str]], List[Union[int, str]]]], k: int = 10) -> float:
    """
    Вычисляет MAP@k по списку предсказаний и списку ground truth.
    """
    assert len(all_preds) == len(all_gts), f"Длины списков не совпадают: {len(all_preds)} vs {len(all_gts)}"
    if not all_preds:
        return 0.0
    aps = [compute_ap_at_k(p, g, k=k) for p, g in zip(all_preds, all_gts)]
    return float(np.mean(aps))


def compute_recall_at_k(all_preds: List[List[Union[int, str]]], all_gts: List[Union[Set[Union[int, str]], List[Union[int, str]]]], k: int = 150) -> float:
    """
    Вычисляет средний Recall@k (какая доля правильных статей найдена среди топ-k кандидатов).
    """
    assert len(all_preds) == len(all_gts), f"Длины списков не совпадают: {len(all_preds)} vs {len(all_gts)}"
    if not all_preds:
        return 0.0
    recalls = []
    for p, g in zip(all_preds, all_gts):
        gt_set = set(map(str, g))
        if not gt_set:
            continue
        preds_set = set(map(str, p[:k]))
        hits = len(gt_set & preds_set)
        recalls.append(hits / len(gt_set))
    return float(np.mean(recalls)) if recalls else 0.0


def get_cv_folds(calib_df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> List[pd.DataFrame]:
    """
    Делит датасет calibration.f на n_splits фолдов, добавляя колонку 'fold'.
    """
    df = calib_df.copy()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df['fold'] = -1
    for fold_idx, (_, val_idx) in enumerate(kf.split(df)):
        df.loc[val_idx, 'fold'] = fold_idx
    return df


def parse_ground_truth(gt_series: pd.Series) -> List[Set[str]]:
    """
    Парсит строку со списком ID (например, "1909 4396") в множество строк.
    """
    return [set(str(val).split()) for val in gt_series]


if __name__ == "__main__":
    # Быстрый unit-тест формулы AP@10 на примере из задачи
    # Пример: если правильные [1909, 4396] и наш список [1909, 4396, 4403, ...], то AP@10 должен быть 1.0
    test_gt = {"1909", "4396"}
    test_pred_perfect = ["1909", "4396", "4403", "2693", "4433"]
    assert np.isclose(compute_ap_at_k(test_pred_perfect, test_gt, k=10), 1.0), "Ошибка расчета AP@10 в идеальном случае"
    
    test_pred_subopt = ["4403", "1909", "2693", "4396"]
    # 1-й хит на позиции 2: prec=1/2. 2-й хит на позиции 4: prec=2/4=0.5. sum=1.0. denominator=min(2, 10)=2 -> AP=0.5
    assert np.isclose(compute_ap_at_k(test_pred_subopt, test_gt, k=10), 0.5), f"AP: {compute_ap_at_k(test_pred_subopt, test_gt, k=10)}"
    print("Unit-тесты метрик успешно пройдены!")
