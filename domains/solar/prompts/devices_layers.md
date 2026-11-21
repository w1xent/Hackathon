# Devices and layers

Return Device and Layer arrays. Reuse prior material_id values for absorber_material_id. Use distinct device_id values for separately described devices or variants. Set device_role to control, target or record only if supported. Capture device_type, architecture, substrate_type and any reported area and area_definition. For each Layer, link to its device_id. Record layer_order from the substrate side, leaving it null if unclear. Record layer_function, layer_material, thickness and fabrication conditions where reported. Preserve ranges and temperature strings as written. Attach evidence for the structure or fabrication of each device and layer.

Provide the physical PDF page and supplied block or cell IDs. For a table, add its device and layer labels in provenance.context. Leave source_fragment unset.

Enumerate each experimentally distinct sample or concentration in results tables and cross-check it with the fabrication description. A shared architecture can apply to several devices only when the article establishes that scope. Preserve each supported variant and its device-linked layer records. Do not treat scan directions as separate devices.

Check every sample row before returning. Keep each supported variant even when its matching prior Material is missing. Leave absorber_material_id empty in that case and preserve the sample label and source cell. Never attach a material from another concentration. For a shared stack with established scope, emit layers linked to each applicable device and cite the shared fabrication evidence.

Enumerate the complete ordered stack for each confirmed device, including contacts, absorber and transport layers present in the source. Use stable device IDs within the answer. Keep shared layers tied to the device variant and include both its sample evidence and the common fabrication evidence when both are available. Leave unknown thickness and processing conditions empty.
