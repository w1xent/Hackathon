# Configurations

Return Configuration. Keep baselines and ablations separate when the paper describes how they differ. Record only reported retrieval, generation, index, embedding, reranking and chunking settings. Retain explicit units for chunk size and overlap. Top-k in the retrieval configuration is separate from k in a metric such as Recall@k. Cite blocks or table cells for reported settings.

If the tokenizer is explicitly reported, copy its exact name into provenance.validation.tokenizer and cite the block that names it.
