# Downloaded Papers

1. [Fact or Fiction: Verifying Scientific Claims](wadden2020_scifact_fact_or_fiction.pdf)
   - **Authors**: David Wadden, Shanchuan Lin, Kyle Lo, Lucy Lu Wang, Madeleine
     van Zuylen, Arman Cohan, Hannaneh Hajishirzi
   - **Venue / Year**: EMNLP 2020 (pp. 7534–7550)
   - **URL**: https://aclanthology.org/2020.emnlp-main.609/
   - **Code/Data**: https://github.com/allenai/scifact
   - **Why relevant**: This is the **anchor paper** — it introduces the SciFact
     dataset and the scientific claim verification task that our hypothesis
     targets. Its `LABELPREDICTION` module (3-way SUPPORTS/REFUTES/NOINFO over
     claim + rationale) is exactly the classification task our lightweight
     TF-IDF + linear baseline addresses. Table 3 provides the label-prediction
     accuracy anchors on the dev set (claim-only 44.5, abstract-only 53.3,
     SciBERT 69.2, BioMedRoBERTa 71.7, RoBERTa-large 75.7). It also documents
     the claim-level splits (train 809 / dev 300 / test 300, test labels
     withheld) and confirms TF-IDF as an accepted lightweight component
     (used for its AbstractRetrieval step).

Chunked page PDFs for deep reading are under `papers/pages/` (6 chunks of 3
pages; see the manifest there).
