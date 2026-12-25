# OPC Process Manual

## 1. Understanding the correction problem

The main objective of OPC is to reduce the difference between the printed contour and the target layout while preserving process-window quality and mask manufacturability.

Maximum EPE measures the worst remaining error. Mean EPE describes overall correction accuracy. The mean of the ten largest errors indicates whether the worst error is isolated or shared by several locations.

A large maximum EPE with a small mean often indicates that a limited set of geometries requires better correction. Similar errors across multiple independent edges favor a common recipe adjustment. A single outstanding error with a clear gap to the remaining errors favors a local correction.

The layout layer identifies whether the target is Poly or Metal. Recipe block names such as `METAL_OPTS` are shared across layouts. Main-layer fragmentation and assist-feature fragmentation have separate controls.

Recipe lengths are expressed in µm. Measured EPE and local displacements are expressed in nm.

## 2. Edge fragmentation

Fragmentation determines which portions of an edge can move independently during OPC.

### Maximum fragment length

Reducing `fragment_max` is an effective way to reduce large EPE across multiple sidewalls. Shorter fragments allow neighboring portions of an edge to receive different corrections.

A substantial reduction in the maximum fragment length is generally more effective than adjusting `fragment_min` alone when long fragments dominate the error. Small changes that leave the subdivision nearly unchanged provide limited additional correction.

### Short-edge eligibility

The `-minlen` qualifier on `fragment_max` restricts subdivision by edge length. An excessive threshold excludes short edges from the intended fragmentation.

Removing `-minlen` allows shorter edges to participate in subdivision while preserving the existing maximum fragment length. When both short-edge exclusion and coarse fragmentation limit correction, reducing `fragment_max` and removing the excessive qualifier together addresses both restrictions.

A retained `-minlen` must exceed `fragment_max`.

### Minimum fragment length

Reducing `fragment_min` allows smaller fragments near corners, line ends and short features. It complements a shorter maximum fragment length.

Lowering the minimum alone leaves the maximum length unchanged. For an unresponsive jog or corner, `jog_freeze` and the corresponding corner fragmentation settings determine whether the feature receives additional correction freedom.

### Evaluating fragmentation

A simultaneous reduction in the original hotspot errors and the worst-ten mean supports further refinement.

When a finer subdivision improves the original hotspots but creates larger errors elsewhere, an intermediate fragment length or gentler movement provides a useful comparison.

## 3. Movement and feedback

### Movement limits

`max_iter_movement` limits edge movement during each OPC iteration. `max_opc_move` limits total permitted movement.

The smaller of the total movement limit and the per-iteration limit multiplied by the total iteration count gives an upper bound on available travel. Actual edge movement depends on the correction response and other constraints.

Increasing a movement limit has little effect when the existing limit is not reached.

### Coordinating fragmentation and movement

Finer fragments require attention to the movement permitted relative to their length.

The ratio `max_iter_movement / fragment_min` describes this relationship. A ratio around 0.20 provides a useful reference scale for the current recipe family.

Reducing both quantities proportionally preserves the relative movement scale. Increasing the movement limit while reducing the minimum fragment length increases the relative movement in both ways.

### Poly and Metal correction

Short Poly edges benefit from fine fragmentation with controlled movement. Excessive movement produces overshoot at sensitive corners and short features. Reducing the movement limit together with finer fragmentation helps control this response.

Dense Metal sidewalls require sufficient movement after subdivision. Persistent errors of the same sign across well-subdivided edges support testing a larger movement limit at fixed fragmentation.

The signed response at the original measurement locations distinguishes insufficient correction from overshoot.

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

For independent hotspots, the improvement in maximum EPE from correcting only the worst hotspot is bounded by its gap to the next unaffected hotspot.

Several nearly equal errors on different edges favor a shared recipe correction. A separated residual with a substantial gap to the next error is a good candidate for local repair.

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

A failed increase in a parameter leaves a decrease untested. A failed combination leaves other combinations open.

A narrow quality-limit violation after a substantial EPE improvement favors a smaller change in the responsible control while retaining the effective part of the correction.

A feasible recipe requires zero MRC and assist-feature printability violations, with Mean EPE and PVB within their specified limits.
