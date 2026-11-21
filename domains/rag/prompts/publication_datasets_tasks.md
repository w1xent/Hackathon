# Publication, datasets and tasks

Return Publication, Dataset and Task. Record one publication and use the scope decision supplied by the extractor. Return separately identifiable task types and evaluated dataset variants. Distinguish version, language and split when the PDF identifies them. Omit background datasets without evaluation evidence. Use stable local IDs and point to the source mentioning each entity.

Inspect the evaluation section for explicitly distinguished groups of questions, such as document-specific questions and topic-specific questions. Keep the evaluated question set distinct from the corpus used for retrieval. Record a separate Dataset only when the paper identifies it as distinct evaluation data. Preserve the reported group label and cite the blocks that define it. Do not infer a train/test split or assign the combined sample size to each group.
