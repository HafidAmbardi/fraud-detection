# Fraud detection with loan reference networks

**RISTEK UI Datathon 2024 · Qualifying round · Team Stack Overfit · 1st place**

Two borrowers have each applied for one loan and listed one reference. What could a model learn by looking one step further?

**[Read the original competition notebook in English](competition.ipynb)** · [Open the four-loan example](reference_network.ipynb) · [Run it locally](#run-the-example)

## The idea that failed

We thought groups of connected borrowers might give us a natural way to split the network into families. A union–find check put everyone into **one connected component**. A component ID would have given every borrower the same value.

We turned to a smaller question. How many other people named the same reference?

```mermaid
flowchart LR
  A[Ari] --> R[Rin]
  B[Bea] --> R
  C[Cia] --> S[Sam]
  R --> S
```

In this fictional network, Ari and Cia look identical if we count only their own applications. Rin appears on two applications. Sam also appears twice, but only one of those applicants, Rin, is a reference for other people. Expanding the neighborhood reveals a difference that the first count misses.

## From loan records to a model

| Step | What we did | Why |
| --- | --- | --- |
| Borrowers | Encoded missing values and combined user attributes | Missing fields appeared more often among flagged users. |
| Loans | Aggregated activity by borrower and by reference contact | The same person could appear in both roles. |
| Network | Used breadth-first search to summarize nearby users | Local neighborhoods varied even within a single component. |
| Classification | Selected features with recursive elimination and tuned XGBoost with Optuna | Each layer introduced more candidate features. |

## What I would test before deployment

Our confusion matrix showed that the classifier missed many fraud cases. A competition ranking alone cannot tell a review team where to set its threshold.

I would rebuild the graph as it existed at each application date, hold out later applications, and compare a borrower-only model against one with network features. At the same daily review capacity, how many additional confirmed cases would the second model catch? A shared reference alone is weak evidence, especially for relatives.

## Reading the submission

[competition.ipynb](competition.ipynb) preserves the team’s training and evaluation code, with English explanations and saved plots. Start at §2.2 for the connectivity test, §4.2.3 for breadth-first search or §6.2 for model limitations.

To rerun it, use a separate working directory with the competition files in `data/` and an empty `plswork/` directory. Run `import seaborn as sns` before the first density plot. The original notebook imports it later and writes a new `requirements.txt` during export. The dataset and trained model are separate from this repository.

## Run the example

Open [reference_network.ipynb](reference_network.ipynb) in Jupyter with a Python 3 kernel and select **Run All**. The example uses only the standard library. The final cell checks the expected features, including a repeated application.

This is a new illustration of the team's approach using fictional records. It omits the competition data, original submission and trained model. It demonstrates feature construction and cannot reproduce the leaderboard score.
