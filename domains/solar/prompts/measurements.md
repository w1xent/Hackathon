# Measurement conditions

Return Measurement rows with stable measurement_id values and link only to known device_id values supported by the context. Use a list when one measurement applies to several devices. Keep forward and reverse sweeps separate and use average only when the source reports it. Capture measurement_type, spectrum, intensity and units, scan conditions, mask, certification, temperature and stability protocol if reported. Do not infer conditions from unrelated rows or from background literature. Attach provenance to each measurement.

Identify the physical PDF page and supplied block or cell IDs. Include measurement labels and sweep directions in provenance.context where available. Leave source_fragment unset.

For every enumerated field, use an exact literal from the response schema. If the source wording has no supported literal or the mapping is uncertain, use null and put the original wording in note. Keep raw conditions as reported. Return one compact object per distinct measurement and omit optional fields without evidence.

Record light_intensity together with its reported intensity_unit and keep forward/reverse conditions distinct. Assign shared conditions to several device IDs only when the article says the method covers them or the source explicitly lists those devices. Do not assume standard illumination when the article gives only a simulator model or an AM spectrum.
