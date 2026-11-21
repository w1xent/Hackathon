# Results

Return Result. Extract the source-reported observations with the original value and unit or scale. Do not infer percent versus fraction from magnitude. Keep different metrics, variants, evaluation cutoffs, aggregation, splits and experimental settings separate. Use metric_k only for an explicitly reported metric cutoff. Link primary results to known experiment, config, dataset and task IDs where supported. Leave uncertain links empty. Mark cited results separately with their citation and omit local experiment links. Cite the relevant cell and row/column context. Preserve distinct reported evidence and use duplicate_of only for a clearly repeated observation.

If a separate header or text note specifies percent versus fraction, use provenance.validation.scale with scale_evidence_kind and the exact scale_evidence_text. Include its source ID when possible and leave the scale null when no wording supports it.

Use evidence_scope on prior records to disambiguate configurations with similar names and different experiments or dataset splits. Copy only the IDs of candidates actually supported by this table or passage. If the context does not distinguish two candidates, leave the corresponding relation null.
