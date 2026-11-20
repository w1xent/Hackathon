# Experimental results

Return one Result per supported observation using a distinct result_id. Separate champion, mean and median when identified, and use a null aggregation if unspecified. Keep measurements and devices linked to their prior IDs only for the corresponding experiment, including scan direction and time point. For repeated mentions of the same observation use duplicate_of to reference the primary row's result_id. Do not collapse contradictions.

Set result_origin to primary for measurements by the authors and cited for values attributed to another work. For cited values keep device_id and measurement_id null and record cited_publication_id if identified. Keep raw_value and raw_unit as printed and leave normalization to role 4. Provide the physical PDF page, available table/figure label, and source_block_ids. Prefer a supplied cell ID. Put short row and column labels, metric, device label or role, and scan direction in provenance.context where available. Leave source_fragment unset for PDF verification. If an identified value cannot be read, use present_not_extractable with the pointer and a null raw_value. Do not invent rows for absent metric and device combinations. Absence of evidence and pending source verification are separate from extraction_status.

If the source identifies a device absent from the input registry, retain its sample label in provenance.context and leave unresolved IDs null. Use an existing measurement only when its device and conditions agree with the source.

Set extraction_status to extracted for a reported value, or present_not_extractable for an explicitly identified but unreadable value.

Keep table, running text and caption mentions as separate source-backed rows when they report the same observation. Use duplicate_of only when the other row is in the same response and agrees on value, device, protocol, origin and aggregation. If the sources give different values for the same device or conditions, return both with separate provenance and leave duplicate_of unset for the conflict. Do not classify prior literature measurements as primary merely because they appear in a results discussion.
