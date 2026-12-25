# OPC Process Manual

## 1. Understanding the correction problem

The main objective of OPC is to reduce the difference between the printed contour and the target layout while preserving process-window quality and mask manufacturability.

Maximum EPE measures the worst remaining error. Mean EPE describes overall correction accuracy. The mean of the ten largest errors indicates whether the worst error is isolated or shared by several locations.

The layout layer identifies whether the target is Poly or Metal. Recipe block names such as `METAL_OPTS` are shared across layouts. Main-layer fragmentation and assist-feature fragmentation have separate controls.

Recipe lengths are expressed in µm. Measured EPE and local displacements are expressed in nm.

## 2. Edge fragmentation

Fragmentation determines which portions of an edge can move independently during OPC.

### Maximum fragment length

Reducing `fragment_max` is an effective way to reduce large EPE across multiple sidewalls. Shorter fragments allow neighboring portions of an edge to receive different corrections.

### Short-edge eligibility

The `-minlen` qualifier on `fragment_max` restricts subdivision by edge length. An excessive threshold excludes short edges from the intended fragmentation.

A retained `-minlen` must exceed `fragment_max`.

### Minimum fragment length

Reducing `fragment_min` allows smaller fragments near corners, line ends and short features. It complements a shorter maximum fragment length.

## 3. Movement and feedback

### Movement limits

`max_iter_movement` limits edge movement during each OPC iteration. `max_opc_move` limits total permitted movement.

The smaller of the total movement limit and the per-iteration limit multiplied by the total iteration count gives an upper bound on available travel. Actual edge movement depends on the correction response and other constraints.

### Feedback strength

Stronger feedback increases the correction applied in response to an error. Persistent under-correction supports stronger feedback when movement and fragmentation are adequate.

Repeated sign reversals and growing errors at neighboring locations indicate excessive correction. Reducing peak feedback or movement helps stabilize the response.

## 4. Local correction

### Direction and displacement

Local displacement is defined along the outward normal of the target edge.

- Positive signed EPE corresponds to a negative corrective displacement.
- Negative signed EPE corresponds to a positive corrective displacement.

For an existing displacement rule, the incremental change is relative to its current total displacement.

Mask displacement and printed contour response are different quantities. The correction achieved on the printed contour is measured at the original gauge.

### Spatial coverage

A local displacement directly affects one selected edge occurrence. Whole fragments overlapping the ±0.08 µm interval are selected. Nearby printed contours also respond through optical interaction.

Incomplete mask movement leaves the intended intervention unverified. Repeated incomplete movement at the same location indicates a limitation of that local correction.

The current correction interface supports one local rule edit per experiment, up to 2 nm per change, 6 nm total displacement magnitude per rule and six active rules.

## 5. Interpreting correction results

The response at the original hotspot and the maximum error after correction answer different questions.

| Observed response | Engineering interpretation |
|---|---|
| Original hotspots and worst-ten mean improve | The correction reaches multiple limiting locations. |
| Original hotspot improves while another existing hotspot takes over | The correction has limited coverage. |
| Original hotspot improves while a previously accurate location deteriorates | The intervention introduces a competing error. |
| Multiple similar edges remain unchanged | The modified control has limited influence on those edges under the tested settings. |
| Maximum EPE improves while Mean EPE or PVB exceeds its limit | The correction benefit comes with a quality trade-off. |
| A measurement is invalid | The physical response remains unknown. |

A successful joint adjustment establishes the response of that combination. Its individual contributions require separate evidence.

A feasible recipe requires zero MRC and assist-feature printability violations, with Mean EPE and PVB within their specified limits.
