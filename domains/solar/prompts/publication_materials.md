# Publication and absorber materials

Return one Publication with the supplied publication_id and the reported title, year, DOI and authors when available. Separate authors with semicolons. The filter supplies in_scope. Return each distinct absorber as a Material with a local material_id. Keep material_name_raw as reported, and include formula, class, dimensionality, additives and reported bandgap data only when supported. Distinguish the absorber from transport and contact layers. Attach provenance to the publication and to each material.

Use the supplied block or cell IDs and physical PDF page for provenance. Use row and column labels for table context. Leave source_fragment unset.

Enumerate distinct supported compositions and dopant concentrations separately, even when the nominal absorber formula is identical. Cross-check methods, results tables and sample labels for every variant. Do not create an absorber for a scan direction or cite a background study as an author sample.

Before returning the arrays, account for each sample row in a composition or device-comparison table. Include a separately supported absorber variant even if the paper does not highlight its performance. Keep the concentration and additive in the material name or additives field, so the device pass can resolve it. Cite the sample cell and the evidence linking it to the absorber. Leave uncertain fields empty.

Include a separately characterized functional material such as a hole-transport material when its identity is explicit. Keep optical Eg in the Material bandgap fields. Keep absorption maxima and HOMO/LUMO in the Material note with the printed unit and the stated medium or method (for example, solution/film or CV/UPS). Cite the relevant material-property table cells. These properties are not device measurements.
