"""COLIEE 2026 Task 1 baseline: reproduction of JNLP @ COLIEE 2026.

JNLP builds on UMNLP's pairwise framework (Curran & Conway, "Similarity Ranking of Case Law
Using Propositions as Features", JSAI-isAI 2024; code: github.com/dzcurran/COLIEE_2024_Task1,
MIT licence). Text processing and the 26 pair features follow UMNLP's code; JNLP's changes
(BM25 candidate filter, positive oversampling, RandomForest / XGBoost / ensemble) are added.

Stages (run in order; GPU stages marked):
    python -m src.jnlp.extract              # 1. paragraphs, citation sections, sentences, quotes, judge, year
    python -m src.jnlp.t5                   # 2. [GPU] fine-tune t5-base proposition model
    python -m src.jnlp.neural               # 3. [GPU] propositions, English filter, mpnet embeddings
    python -m src.jnlp.pairs --split dev    # 4. [GPU helps] BM25 candidates + 26 pair features
    python -m src.jnlp.model --split dev    # 5. RandomForest / XGBoost / MLP / ensemble + cutoff + F1
"""
