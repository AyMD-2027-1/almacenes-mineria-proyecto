| Variante | PR-AUC | ROC-AUC | F1 macro (0.50) | Umbral | Precisión | Recall | Limpias de urbano latino marcadas | Error medio del índice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + regresión logística (C=3), el elegido | 0.774 ± 0.012 | 0.860 | 0.766 | 0.66 | 0.85 | 0.47 | 26% | 2.5 puntos |
| Embeddings multilingual-e5-base + regresión logística | 0.770 ± 0.023 | 0.863 | 0.772 | 0.70 | 0.85 | 0.42 | 22% | 3.9 puntos |
| Embeddings qwen3-embedding-0.6b + regresión logística | 0.755 ± 0.029 | 0.858 | 0.751 | 0.66 | 0.83 | 0.43 | 24% | 5.1 puntos |
| Combinación de las anteriores | 0.797 ± 0.021 | 0.881 | 0.786 | 0.68 | 0.86 | 0.50 | 31% | 1.6 puntos |
