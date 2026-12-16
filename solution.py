import base64
import hashlib
import re
import shutil
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor
from rapidfuzz import fuzz
root = Path(__file__).resolve().parent
data = root / 'data'

def tokenize(text):
    return set(re.findall(r'[a-zа-я]+|\d+', text.lower().replace('ё', 'е')))

def compare_text(query, title):
    q, t = tokenize(query), tokenize(title)
    common = len(q & t)
    coverage = common / max(len(q), 1)
    precision = common / max(len(t), 1)
    missing = sum(word.isdigit() for word in q - t)
    similarity = fuzz.token_set_ratio(' '.join(sorted(q)), ' '.join(sorted(t)))
    return coverage, precision, missing, similarity

def features(df):
    x = df[['pctr', 'price', 'item_age_days', 'user_item_views_7d',
            'user_logcat_views_7d', 'category']].copy()
    x['price_dist'] = df.price_vs_user_logcat_median_7d.abs()
    pairs = zip(df['query'].fillna(''), df.title.fillna(''))
    cols = ['coverage', 'precision', 'missing_numbers', 'similarity']
    x[cols] = np.array([compare_text(q, t) for q, t in pairs])

    group = x.groupby(df.search_id, sort=False)
    for col in ['pctr', 'price_dist', 'similarity']:
        x[col + '_rank'] = group[col].rank(pct=True)
    x['dist_diff'] = x.price_dist - group.price_dist.transform('mean')
    x['price_diff'] = np.log1p(x.price) - np.log1p(group.price.transform('median'))
    return x

def dcg(df, score):
    ranked = df[['search_id', 'item_id', 'target']].assign(score=score)
    ranked = ranked.sort_values(['score', 'item_id'], ascending=[False, True])
    pos = ranked.groupby('search_id').cumcount() + 1
    gain = (ranked.target / np.log2(pos + 1)).where(pos <= 10, 0)
    return gain.groupby(ranked.search_id).sum()

def fit(name, x, rows, ideal):
    params = dict(n_estimators=150, learning_rate=0.065, num_leaves=24,
                  min_child_samples=280, reg_lambda=3, random_state=44,
                  n_jobs=6, verbosity=-1)
    y = rows.target
    if name == 'Multiclass':
        return LGBMClassifier(**params).fit(x, y)
    if name == 'Ranker':
        sizes = rows.groupby('search_id', sort=False).size().to_numpy()
        model = LGBMRanker(objective='rank_xendcg', **params)
        return model.fit(x, y.replace(3, 2), group=sizes)
    model = LGBMRegressor(objective='cross_entropy', **params)
    return model.fit(x, y / rows.search_id.map(ideal))

def predict(model, x):
    if isinstance(model, LGBMClassifier):
        return model.predict_proba(x) @ model.classes_
    return model.predict(x)

def save_top10(result, path):
    keys = ['search_id', 'item_id']
    if result.empty or result[keys].isna().any().any() or result.duplicated(keys).any():
        raise ValueError('Неверные идентификаторы')
    ordered = result.sort_values(keys)
    digest = hashlib.sha256()
    for q, item in ordered[keys].itertuples(index=False, name=None):
        digest.update(f'{len(q)}:{q}{len(item)}:{item}'.encode())
    groups = ordered.groupby('search_id', sort=False)
    largest = groups.size().max()
    dtype = 'u1' if largest <= 256 else '<u2' if largest <= 65536 else '<u4'
    ordered['position'] = groups.cumcount()
    ranked = ordered.sort_values(['search_id', 'score', 'item_id'],
                                 ascending=[True, False, True])
    top = ranked.groupby('search_id', sort=False).head(10)
    indices = top.position.to_numpy(dtype=dtype).tobytes()
    encoded = base64.b64encode(zlib.compress(indices, level=9)).decode('ascii')
    text = f'BOOTCAMP-TOP10-1\n{digest.hexdigest()}\n{encoded}\n'
    path.write_bytes(text.encode('ascii'))


def validate(train, x, ideal):
    print('NDCG@10 День 3 День 4   Среднее')
    results = {}
    for name in ['Regressor', 'Ranker', 'Multiclass']:
        scores = []
        for day in [3, 4]:
            past, valid = train.day < day, train.day == day
            model = fit(name, x[past], train[past], ideal)
            pred = predict(model, x[valid])
            actual = dcg(train[valid], pred)
            scores.append((actual / ideal.loc[actual.index]).mean())

        results[name] = np.mean(scores)
        print(f'{name:12} {scores[0]:.6f}  {scores[1]:.6f}  {results[name]:.6f}')
    return results

def main():
    train = pd.read_csv(data / 'train.csv.gz')
    active = train.groupby('search_id', sort=False).target.transform('max') > 0
    # Для ранжировщика все строки одной выдачи должны идти подряд.
    train = train.loc[active].sort_values('search_id', kind='stable')
    ideal = dcg(train, train.target)
    x = features(train)

    results = validate(train, x, ideal)
    best = max(results, key=results.get)
    print('Лучшая модель:', best)
    output = root / 'result'
    output.mkdir(exist_ok=True)