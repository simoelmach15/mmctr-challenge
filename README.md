# MM-CTR Challenge : prédiction de clics multimodale (Task 1 et Task 2)

Travail réalisé dans le cadre du Master Big Data & Systèmes Intelligents (FSDM, USMBA Fès), sur le **MM-CTR Challenge** (workshop EReL@MIR, WebConf 2025).

**Auteur :** Mohammed El Machrouhi

## Contexte

Le but est de prédire la probabilité qu'un utilisateur clique sur une vidéo (CTR) à partir de son historique et du contenu des vidéos (texte et image). Le jeu de données est **MicroLens-1M_x2** (micro-vidéos). La métrique est l'**AUC**.

Le challenge comporte deux tâches :

- **Task 1** : produire un embedding de 128 dimensions par vidéo. Le modèle de prédiction (DIN) reste fixe.
- **Task 2** : améliorer le modèle de prédiction, avec les embeddings fournis par les organisateurs.

Liens :

- Page du challenge : https://erel-mir.github.io/challenge/mmctr-track2/
- Plateforme d'évaluation (Codabench) : https://www.codabench.org/competitions/5372/
- Code de la baseline (FuxiCTR) : https://github.com/reczoo/WWW2025_MMCTR_Challenge
- Données : https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files

## Contenu du dépôt

```
.
├── README.md
├── .gitignore
├── Graphical Abstract.png
├── task1/
    ├── task1_pca_bert_clip.ipynb      # PCA(BERT, 64 dim.) + PCA(CLIP, 64 dim.)
    └── task1_courbes_auc.png          # courbes AUC
└── task2/
    ├── task2_dim32.ipynb              # embedding_dim = 32
    ├── task2_drop03.ipynb             # net_dropout = 0,3
    ├── task2_reg1e5.ipynb             # embedding_regularizer = 1e-5
    ├── task2_lr5e4.ipynb              # learning_rate = 5e-4
    └── task2_ecarts_auc.png           # ecarts AUC
```

Les notebooks clonent le code de la baseline depuis son dépôt d'origine : ce code n'est pas recopié ici.

## Résultats

Tous les scores sont des **AUC de validation** (meilleure époque).

### Task 1 : embeddings

| Essai | Embedding de 128 dimensions | Meilleur AUC |
|---|---|---|
| Référence | Fourni par les organisateurs | 0,7603 |
| Expérience 1 | PCA(BERT, 64) + PCA(CLIP, 64), standardisés | 0,7598 |
| Expérience 2 | PCA(BGE, texte, 64) + PCA(CLIP, 64) | 0,7586 (notebook non inclus dans ce dépôt) |

Aucun gain mesurable : les embeddings des organisateurs sont conservés pour la Task 2.

### Task 2 : modèle

Les embeddings sont ceux des organisateurs, l'architecture est inchangée, et chaque essai ne modifie qu'un seul hyperparamètre. Réglages de la référence : `embedding_dim` 64, `embedding_regularizer` 1e-6, `net_dropout` 0,1, `learning_rate` 1e-3, `batch_size` 8192.

| Essai | Changement | AUC de validation | Écart avec la référence |
|---|---|---|---|
| Référence | aucun | 0,7603 | n.a. |
| dim32 | `embedding_dim` = 32 | 0,7595 | −0,0008 |
| drop03 | `net_dropout` = 0,3 | 0,7579 | −0,0024 |
| **reg1e5** | `embedding_regularizer` = 1e-5 | **0,7710** | **+0,0107** |
| lr5e4 | `learning_rate` = 5e-4 | 0,7558 | −0,0045 |

## Méthode

**Task 1.** Les embeddings BERT (texte, 768 dimensions) et CLIP (image, 1024 dimensions) fournis dans `item_raw_feature.parquet` sont standardisés, réduits chacun à 64 dimensions par PCA, puis concaténés (128 dimensions). Les valeurs sont rééchelonnées à un écart-type de 0,29 (celui des embeddings d'origine), et une ligne de zéros est ajoutée en tête (identifiant 0, utilisé pour le remplissage). Le résultat remplace la colonne `item_emb_d128` de `item_info.parquet`.

**Task 2.** Le modèle DIN de la baseline est entraîné avec les embeddings d'origine. Chaque notebook modifie un seul hyperparamètre dans la configuration, entraîne le modèle (arrêt après deux époques sans amélioration, 10 époques au maximum) et produit un fichier de prédictions.

## Reproduire les résultats

1. Télécharger les données (lien ci-dessus) et les ajouter à un notebook Kaggle sous forme de dataset (5 fichiers `.parquet`).
2. Importer le notebook voulu, activer le **GPU** et **Internet**.
3. Exécuter les cellules dans l'ordre. Un entraînement dure environ une heure sur un GPU T4.

Les données et les modèles entraînés ne sont pas versionnés (voir `.gitignore`).

## Limites

- Les scores sont des AUC de **validation**. Le meilleur de 4 essais (Task 2) est choisi sur cette même validation, ce qui peut le surestimer légèrement.
- La version `x1` du jeu de données contenait des fuites d'étiquettes (signalé par les organisateurs). Ce travail utilise la version `x2`.
- Les écarts entre les embeddings de la Task 1 sont trop petits pour conclure à une différence. Le bruit entre graines aléatoires différentes n'a pas été mesuré.

## Références

- Baseline et modèle DIN : dépôt `reczoo/WWW2025_MMCTR_Challenge`, bibliothèque FuxiCTR (licence Apache 2.0).
- Jeu de données : MicroLens (micro-vidéos), version MicroLens-1M_x2 du challenge.
