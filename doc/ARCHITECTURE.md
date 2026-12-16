# Reconstructing note charts from gameplay video with EZ2Re:Chart v2

## Abstract

A tap may appear in dozens of video frames, while a hold may scroll partly out of view before its tail becomes visible. EZ2Re:Chart v2 uses this repeated, sometimes incomplete evidence to infer a lane, a note type, and a beat position. It estimates the motion shared by the lanes, combines sightings in a common pixel coordinate, and selects compatible notes within each lane. Converting these selections to beats requires a separate timing reference. The project is a work in progress (WIP). Current development focuses on improving note detection and beat placement in 5K recordings of fixed-BPM songs.

```mermaid
flowchart TD
    obs["Observe note shapes and brightness in video frames"] --> motion["Estimate shared scroll"]
    obs --> decode["Combine evidence and select compatible notes in each lane"]
    motion --> decode
    decode -->|Selections and alternatives| draft["Editable draft (draft.json)"]
    obs --> lines["Number observed measure lines from beat zero"]
    lines --> draft
    draft --> review["Chart image, photos and overlay"]
```

## 1. Inputs and observations

The song configuration supplies the recording, its profile, and the song's BPM. The profile describes the lane boundaries, judgment line, and templates for taps, hold heads, and hold tails. During video decoding, the extractor preserves each frame's presentation timestamp and source frame number. A requested analysis interval uses the same time origin as the full recording, so a note found in a short extraction can still be traced to the original frame. [Configuration](../src/ez2rc/v2/config.py) · [Frame timing](../src/ez2rc/v2/capture.py)

After locating the panel, the extractor measures brightness and vertical edges row by row in each lane. The boundaries of bright regions and peaks in the edge signal identify rows worth searching. Around each row, normalized template correlation gives a location and score for each of the three endpoint shapes. Keeping all three lets a later observation change the interpretation of an apparent tap. The extractor also retains the row brightness between endpoints, which can reveal a hold body, and flags matches clipped by the visible area or affected by the judgment line. [Frame observations](../src/ez2rc/v2/observation.py)

## 2. Shared scroll and evidence accumulation

The estimator compares landmarks of the same type in the same lane across frames. It excludes stationary features from votes for moving scroll and matches landmarks in vertical order, using each at most once per proposed displacement and type within a lane. For a given proposal it takes the median displacement within each contributing lane, then the median across lanes. This limits the influence of a dense run of notes in one lane. If two displacements explain the observations comparably well, their spread contributes to the motion uncertainty. [Motion estimation](../src/ez2rc/v2/motion.py)

Let $S_t$ denote cumulative scroll at frame $t$, $y_J$ the judgment-line row, and $y_t$ the top row of a matched template. Screen rows increase downwards. The decoder uses the verified offset $\delta_k$ for endpoint type $k$, or zero when that offset is unverified. It places the observation at

$$
q = S_t + y_J - (y_t + \delta_k).
$$

![Across six frames, scroll rises from 0 to 60 pixels while the distance to the judgment line falls from 72 to 12 pixels. Their sum stays at 72 pixels.](images/scroll-coordinate.svg)

*Figure 1. In this illustrative example, a head starts 72 pixels above the judgment line with zero endpoint offset. Each frame adds 12 pixels of scroll and closes the gap by 12 pixels, so every sighting lands at $q = 72$.*

In one scan of the observations, the decoder keeps each endpoint's source ID and distributes row brightness between neighboring pixel bins. Repeated displays have a bounded contribution. The decoder distinguishes a dark gap inside a possible hold from a gap with no usable evidence. [Evidence accumulation](../src/ez2rc/v2/decode.py)

## 3. Selecting taps and holds

The decoder groups nearby endpoint sightings into candidate sites. A site may support both a tap and a hold head. A later tail with a bright body between the two sites strengthens the hold interpretation. The decoder also considers incomplete holds so that a recording boundary need not force a visible head to become a tap. Each candidate receives an additive cost from endpoint support, body coverage, missing ends, and evidence that the expected body is absent. These costs rank interpretations. [Candidate construction and costs](../src/ez2rc/v2/decode.py)

For each lane, the decoder orders the sites and body boundaries and assigns them integer indices. A candidate $c$ uses an inclusive interval $[i_c,j_c]$ of these indices at cost $w_c$. Sharing an index makes two candidates incompatible. Let $D(v)$ be the minimum cost of explaining the first $v$ indices, with $D(0)=0$. The two terms below correspond to skipping one index as noise at zero cost or selecting a candidate that ends there.

$$
D(v) = \min\!\left(\{D(v-1)\}\;\cup\;
      \{D(i_c)+w_c \mid j_c+1=v\}\right), \qquad v\geq 1.
$$

Backtracking gives one minimum-cost interpretation. A reverse pass gives the best continuation after each candidate. Together the two passes determine how much the best *whole-lane* cost would increase if a competing candidate were included. Alternatives within the configured margin survive for review. A strong local head match can thus lose to a tap if the proposed hold would also consume evidence for a neighboring note. [Lane decoding](../src/ez2rc/v2/decode.py)

## 4. From pixels to musical beats

The spatial method tracks thin horizontal lines shared by the lanes. In the video draft, the first identified line establishes beat zero. The extractor uses the supplied BPM and the times when later lines cross the same screen row to locate measure boundaries across meter changes. It flags ambiguous or possibly missing lines for review. [Measure-line tracking and numbering](../src/ez2rc/v2/barline_grid.py)

Numbered lines act as anchors for a shared positive scale in pixels per beat. The solver constrains that scale and the distances from an endpoint to the anchors using the recorded positions and their bounds. An endpoint can then have a range of feasible beats. A uniquely placed start can constrain other starts through shared frames. The draft keeps optical estimates alongside grid candidates and requires a positive hold duration. [Spatial constraints](../src/ez2rc/v2/spatial_constraints.py) · [Grid refinement](../src/ez2rc/v2/draft_start_grid.py)

The timing stage loads each observation chunk once. Line tracking, tap and hold checks, and source-frame selection share these measurements. A recovered line can fill a visible gap but cannot serve as independent evidence for another recovery. Joint tap assignments share a scale interval. When two placements differ by one common shift, the reviewer can choose between them as a group.

## 5. Outputs, review, and limitations

The editable `.ez2rc/draft.json` retains selected candidates, alternatives, and source frames for review. The draft assigns a tap or hold start when the evidence supports a single grid position. It estimates a hold end from the midpoint of its measured range. To trace a pictured note, follow its `evidence.event_id` from the draft into `.ez2rc/artifacts/events.json`. [Draft projection](../src/ez2rc/v2/draft_projection.py)

The bundled profile's tap, head, and tail timing offsets remain unverified. A head may be visible in several frames while its release falls outside the recording altogether. The source photos let a reviewer inspect which shapes were actually visible, and the overlay lets them compare draft positions with the moving notes. Edits update the draft while preserving the original automatic decision for inspection. [Bundled profile](../src/ez2rc/v2/resources/ez2on_5k_1080p_speed8.toml) · [Reviewing a v2 draft](USAGE.md#review-the-draft)

## 6. Reproducing an inference

A run records its configuration and stage cache IDs in `.ez2rc/run.json`. With the saved observations, including their frame timestamps, `reconstruct` can repeat the inference without decoding the recording again. For example, changing only the decoder's ambiguity margin permits a comparison using the same observations and motion estimates. A change to the templates or analysis interval requires fresh observations. [Run orchestration](../src/ez2rc/v2/runner.py) · [Cache identity and validation](../src/ez2rc/v2/storage.py)

The regression tests check individual steps on generated inputs. The lane-decoder test enumerates all compatible selections in small candidate sets and compares their costs with the dynamic program. Timing tests check that missing measure lines preserve gaps in the count. These checks concern the behavior of the algorithms on those inputs. [Decoder tests](../tests/test_v2_decode.py) · [Measure-line tests](../tests/test_v2_barline_grid.py)
