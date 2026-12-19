# Part II: embeddings

Replications of the papers in Part II of the [overview page](https://vibhuverma17.github.io/nn2llms/alexnet-to-llms.html). All three have been run:

- [word2vec](word2vec/) (Mikolov et al., 2013): skip-gram and CBOW, scored on word analogies. On text8 (50× less text than the paper) the training tricks reproduce: subsampling is faster, more negatives help. The best run gets 24% on analogies vs the paper's 61%.
- [BERT](bert/) (Devlin et al., 2018): fine-tuning on GLUE, and fine-tuning vs frozen features for NER. Matches the paper's dev scores (SST-2 92.8 vs 92.7); without pre-training the same network loses 11–12 points.
- [Sentence-BERT](sbert/) (Reimers & Gurevych, 2019): sentence embeddings, scored on STS benchmarks. NLI training lifts BERT's averaged vectors from 52.6 to 73.4 (paper 74.9); STSb training gives 84.3 (paper 84.7).

## Papers without an experiment

| Paper | Why no experiment |
|---|---|
| RoBERTa (Liu et al., 2019) | It's BERT retrained with more data and compute, so there's no new idea to replicate at our scale. |
| Matryoshka (Kusupati et al., 2022) | It needs large models and a lot of data to train, beyond a Mac mini. |
| E5-Mistral (Wang et al., 2024) | It fine-tunes a 7B-parameter LLM, far too big to run here. Part 13 may get a small look at GPT-2's embedding table instead. |
